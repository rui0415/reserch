from high_resolution.embed_conditioned_policy import MinecraftPolicy
import numpy as np
import torch as th
import wandb
import argparse
import os
import json
from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
from accelerate.utils import set_seed
from high_resolution.data.minecraft_dataset import MinecraftDataset, load_sampling
from torch.utils.data import DataLoader
from high_resolution.VPT.agent import POLICY_KWARGS
from high_resolution.helpers import object_to_torch_and_device, Timer
from high_resolution.VPT.lib.tree_util import tree_map
import datetime
import math
import torch.nn.functional as F

def calc_loss(student_vec, teacher_vec):
    cos_sim = 1 - F.cosine_similarity(student_vec, teacher_vec, dim=-1).mean()
    mse = F.mse_loss(student_vec, teacher_vec)
    return cos_sim, mse

def load_weights(policy: th.nn.Module, path: str, device: th.device) -> th.nn.Module:
    """Load model weights from a path, avoiding shape mismatches."""

    state_dict = th.load(path, map_location=device)
    state_dict = {k.replace("net.img_process.", ""): v for k, v in state_dict.items()}

    model_state_dict = policy.state_dict()

    matched_weights = {}
    unmatched_weights = {}

    for k, v in state_dict.items():
        # キーが存在し、かつシェイプが一致する場合
        if k in model_state_dict and v.shape == model_state_dict[k].shape:
            matched_weights[k] = v
        else:
            unmatched_weights[k] = v

    # ログ出力の改善
    print(f"Matched: {len(matched_weights)} layers")
    print(f"Unmatched/Skipped: {len(unmatched_weights)} layers")

    for k, v in unmatched_weights.items():
        if k in model_state_dict:
            # キーはあるがシェイプが違う場合 (今回のFC層など)
            current_shape = model_state_dict[k].shape
            print(f" - Shape mismatch: {k} | Loaded: {v.shape} vs Current: {current_shape}")
        #else:
        #    # キー自体が現在のモデルにない場合
        #    print(f" - Extra key ignored: {k}")

    policy.load_state_dict(matched_weights, strict=False)

    return policy

def get_chunk(x, t, trunc_t):
    if isinstance(x, th.Tensor):
        return x[:, t:t + trunc_t]
    else:
        return [y[t:t + trunc_t] for y in x]

def get_wandb_id(checkpoint_dir):
    if not os.path.exists(os.path.join(checkpoint_dir, "wandb_id.txt")):
        os.makedirs(checkpoint_dir, exist_ok=True)
        wandb_id = wandb.util.generate_id()
        with open(os.path.join(checkpoint_dir, "wandb_id.txt"), "w") as f:
            f.write(wandb_id)
        return wandb_id
    with open(os.path.join(checkpoint_dir, "wandb_id.txt"), "r") as f:
        wandb_id = f.read()
    return wandb_id

def run_validation_resnet(student_policy, teacher_policy, high_val_dataloader, args, device, accelerator):
    val_loss_sum = 0
    val_n = 0

    val_batch = 0
    total_batch = len(high_val_dataloader)

    student_policy.eval()
    with th.no_grad():
        for val_high_obs, _, val_firsts in high_val_dataloader:
            val_batch += 1
            val_T = val_firsts.shape[1]
            val_bsz = val_firsts.shape[0]
            for val_t in range(0, val_T, args.trunc_t):
                val_obs_chunk = tree_map(lambda x: get_chunk(x, val_t, args.trunc_t), val_high_obs)
                val_obs_chunk = object_to_torch_and_device(val_obs_chunk, device)
                val_img_high = val_obs_chunk['img'].to(device)
                val_b, val_t_chunk = val_img_high.shape[:2]
                val_img_high_flat = val_img_high.reshape(val_b * val_t_chunk, *val_img_high.shape[2:])
                val_x_ch_first = val_img_high_flat.float().permute(0, 3, 1, 2)
                val_img_low_flat = F.interpolate(val_x_ch_first, size=(128, 128), mode='bilinear', align_corners=False)
                val_img_low = val_img_low_flat.permute(0, 2, 3, 1)
                val_img_low = val_img_low.reshape(val_b, val_t_chunk, 128, 128, 3)

                # Student model forward
                val_img_high = img_preprocess(val_img_high)
                val_student_vec = student_policy(val_img_high)

                del val_img_high_flat
                del val_img_high
                del val_x_ch_first

                # Teacher model forward
                val_img_low = img_preprocess(val_img_low)
                val_teacher_vec = teacher_policy(val_img_low)

                # Compute loss
                val_cos_sim, val_mse = calc_loss(val_student_vec, val_teacher_vec)
                val_loss = val_cos_sim + val_mse
                val_loss_sum += accelerator.gather(val_loss).mean().item()
                val_n += 1

                # Clean up
                del val_img_low_flat, val_img_low, val_student_vec, val_teacher_vec

            if accelerator.is_main_process:
                print(f"\tFinished validation batch {val_batch}/{total_batch} "
                      f"(bsz={val_bsz}, val_every_nth={args.val_every_nth})")
    avg_val_loss = val_loss_sum / val_n if val_n > 0 else 0
    return avg_val_loss

def get_lr(args, num_frames_processed):
    min_lr = 0

    # 1) linear warmup for warmup_iters steps
    if num_frames_processed < args.warmup_frames:
        return args.learning_rate * num_frames_processed / args.warmup_frames
    # 2) if it > lr_decay_iters, return min learning rate
    if num_frames_processed > args.n_frames * 1.1:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (num_frames_processed - args.warmup_frames) / (args.n_frames * 1.1 - args.warmup_frames)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1
    return min_lr + coeff * (args.learning_rate - min_lr)

def resume_training(checkpoint_dir, accelerator):
    accelerator.load_state(checkpoint_dir)
    # open the n_steps file and read the number of steps
    with open(os.path.join(checkpoint_dir, "n_batches.txt"), "r") as f:
        n_batches = int(f.read())
    with open(os.path.join(checkpoint_dir, "best_val_loss.txt"), "r") as f:
        best_val_loss = float(f.read())
    return n_batches, best_val_loss

def save_checkpoint(checkpoint_dir, accelerator, n_batches, best_val_loss):
    # Save the state of the accelerator
    accelerator.save_state(checkpoint_dir)
    # Save the number of steps
    with open(os.path.join(checkpoint_dir, "n_batches.txt"), "w") as f:
        f.write(str(n_batches))
    # Save the best validation loss
    with open(os.path.join(checkpoint_dir, "best_val_loss.txt"), "w") as f:
        f.write(str(best_val_loss))

def img_preprocess(img):
    img = img / 255.0
    return img

def main(args):
    set_seed(args.seed)
    out_weights_dir = os.path.dirname(args.out_weights)
    os.makedirs(out_weights_dir, exist_ok=True)

    best_val_loss = np.inf
    best_weights = args.out_weights.replace('.weights', '_best.weights')

    #ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(log_with="wandb",
                              kwargs_handlers=[ddp_kwargs],
                              gradient_accumulation_steps=args.gradient_accumulation_steps)

    if accelerator.is_main_process:
        wandb_id = get_wandb_id(args.checkpoint_dir)

        accelerator.init_trackers("vpt_finetune",
                                init_kwargs={
                                    "wandb": {
                                        "resume": "allow",
                                        "id": wandb_id,
                                        "allow_val_change": True,
                                    }
                                })

    if accelerator.is_main_process:
        # Add the config to wandb
        wandb.config.update(args, allow_val_change=True)

    if accelerator.is_main_process:
        print(accelerator.state)
        print(accelerator.device)
    device = accelerator.device

    s = 32
    th.nn.functional.conv2d(th.zeros(s, s, s, s, device=device), th.zeros(s, s, s, s, device=device))

    teacher_policy_kwargs = POLICY_KWARGS.copy()
    student_policy_kwargs = POLICY_KWARGS.copy()

    teacher_policy_kwargs['img_shape'] = [128, 128, 3]
    student_policy_kwargs['img_shape'] = [args.resolution[0], args.resolution[1], 3]

    teacher_policy = MinecraftPolicy(**teacher_policy_kwargs).img_process
    teacher_policy = load_weights(teacher_policy, args.in_weights, device)
    student_policy = MinecraftPolicy(**student_policy_kwargs).img_process
    student_policy = load_weights(student_policy, args.in_weights, device)

    student_policy.to(device)
    teacher_policy.to(device)

    for param in teacher_policy.parameters():
        param.requires_grad = False

    if accelerator.is_main_process:
        # Format in millions (M) of parameters
        total_trainable_params = sum(p.numel() for p in student_policy.parameters() if p.requires_grad)
        print(f"Total trainable parameters: {total_trainable_params / 1e6:.2f}M")

    train_episodes, val_episodes = load_sampling(args.sampling_dir, args.sampling)

    high_dataset = MinecraftDataset(train_episodes,
                                    args.T,
                                    args.min_btwn_goals,
                                    args.max_btwn_goals,
                                    args.p_uncond,
                                    args.data_limit,
                                    resolution=args.resolution)

    high_val_dataset = MinecraftDataset(val_episodes,
                                    args.T,
                                    args.min_btwn_goals,
                                    args.max_btwn_goals,
                                    args.p_uncond,
                                    args.data_limit,
                                    every_nth=args.val_every_nth,
                                    resolution=args.resolution)

    high_dataloader = DataLoader(high_dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=True)
    high_val_dataloader = DataLoader(high_val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, drop_last=True)


    if accelerator.is_main_process:
        print(f"High-res training samples: {len(high_dataset)}")
        print(f"High-res validation samples: {len(high_val_dataset)}")

    optimizer = th.optim.AdamW(student_policy.parameters(), lr=3e-4)

    student_policy, optimizer, high_dataloader, high_val_dataloader = accelerator.prepare(
        student_policy, optimizer, high_dataloader, high_val_dataloader
    )

    teacher_policy.to(accelerator.device)

    real_bsz = args.batch_size * accelerator.num_processes # accounting for parallelism
    epoch_len = len(high_dataloader) * (args.T // args.trunc_t)

    frames_per_step = args.trunc_t * real_bsz
    if accelerator.is_main_process:
        # This batch size is num frames per gradient step
        print(f'Batch size in frames: {frames_per_step * args.gradient_accumulation_steps:,}')
    val_freq = args.val_freq

    if accelerator.is_main_process:
        print(f'Starting training at {datetime.datetime.now()}...')

    timer = Timer('timings')

    n_steps, n_batches, sum_loss, n_loss = 0, 0, 0, 0

    if args.checkpoint_dir:
        if os.path.exists(os.path.join(args.checkpoint_dir, "n_batches.txt")):

            with accelerator.main_process_first():
                resume_to_n_batches, best_val_loss = resume_training(args.checkpoint_dir, accelerator)

            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, th.Tensor):
                        state[k] = v.to(accelerator.device)
        else:
            if accelerator.is_main_process:
                print(f'Checkpoint folder {args.checkpoint_dir} exists '
                      f'but no checkpoint found, starting from scratch...')
                # Save everything
                save_checkpoint(args.checkpoint_dir, accelerator, n_steps, best_val_loss)
            resume_to_n_batches = 0

    n_batches_per_epoch = len(high_dataloader)
    cur_epoch = resume_to_n_batches // n_batches_per_epoch

    remaining_batches_to_skip = resume_to_n_batches % n_batches_per_epoch
    n_batches = resume_to_n_batches
    if remaining_batches_to_skip == 0:
        epoch_dataloader = high_dataloader
    else:
        epoch_dataloader = accelerator.skip_first_batches(high_dataloader, remaining_batches_to_skip)
        n_steps = resume_to_n_batches * (args.T // args.trunc_t)
        if accelerator.is_main_process:
            print(f'Skipped to epoch {cur_epoch} using the RNG state from the checkpoint...')
            print(f'Skipping {remaining_batches_to_skip:,} steps in this epoch to get to step {n_steps:,}...')


    end_training = False

    while n_steps * frames_per_step < args.n_frames and not end_training:
        for high_obs, _, firsts in timer.time_iter(epoch_dataloader, 'dataloader'):
            n_batches += 1
            if n_steps * frames_per_step >= args.n_frames:
                end_training = True
                break

            student_policy.train()
            bsz, T = firsts.shape[:2]
            assert T == args.T
            timer.throughput('frames', T * real_bsz)

            for t in range(0, T, args.trunc_t):
                with accelerator.accumulate(student_policy):
                    num_frames_processed = n_steps * frames_per_step
                    lr = get_lr(args, num_frames_processed)
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr

                    metrics_log = {}

                    with timer.time('data prep'):
                        obs_chunk = tree_map(lambda x: get_chunk(x, t, args.trunc_t), high_obs)
                        obs_chunk = object_to_torch_and_device(obs_chunk, device)
                        img_high = obs_chunk['img'].to(device)
                        b, t = img_high.shape[:2]
                        img_high_flat = img_high.reshape(b * t, *img_high.shape[2:])
                        x_ch_first = img_high_flat.float().permute(0, 3, 1, 2)

                        img_low_flat = F.interpolate(x_ch_first, size=(128, 128), mode='bilinear', align_corners=False)
                        img_low = img_low_flat.permute(0, 2, 3, 1)
                        img_low = img_low.reshape(b, t, 128, 128, 3)

                    with timer.time('teacher model forward'):
                        with th.no_grad():
                            img_low = img_preprocess(img_low)
                            teacher_vec = teacher_policy(img_low)

                        del img_low_flat
                        del x_ch_first
                        del img_low

                        img_high = img_preprocess(img_high)
                        student_vec = student_policy(img_high)

                        del img_high_flat
                        del img_high

                        # Store the last vectors for logging
                        last_student_vec = student_vec.detach()
                        last_teacher_vec = teacher_vec.detach()

                        cos_sim, mse = calc_loss(student_vec, teacher_vec)
                        loss = cos_sim + mse

                    # Backprop
                    with timer.time('train backward'):
                        optimizer.zero_grad()
                        accelerator.backward(loss)

                    with timer.time('train clip grad'):
                        accelerator.clip_grad_norm_(student_policy.parameters(), args.max_grad_norm)

                    with timer.time('train optimizer step'):
                        optimizer.step()

                    n_steps += 1
                    sum_loss += loss.item()
                    n_loss += 1

                    if (n_steps - 1) % args.log_freq == 0 or (n_steps - 1) % val_freq == 0:
                        avg_loss = sum_loss / n_loss

                        cur_learning_rate = optimizer.param_groups[0]['lr']
                        # Log vector statistics
                        if accelerator.is_main_process:
                            student_vec_np = last_student_vec.cpu().numpy()
                            teacher_vec_np = last_teacher_vec.cpu().numpy()
                            metrics_log.update({
                                "student_vec_hist": wandb.Histogram(student_vec_np.flatten()),
                                "teacher_vec_hist": wandb.Histogram(teacher_vec_np.flatten()),
                            })
                        # Extend accelerator_log with training metrics
                        metrics_log.update({
                            "loss": avg_loss,
                            "cos_sim": cos_sim.item(),
                            "mse": mse.item(),
                            "step": n_steps,
                            "processed_frames": n_steps * frames_per_step,
                            "epoch": n_steps / epoch_len,
                            "learning_rate": cur_learning_rate
                        })
                        sum_loss = 0
                        n_loss = 0

                        # Save model weights and checkpoint
                        if (n_steps - 1) % args.save_checkpoint_freq == 0:
                            if accelerator.is_main_process:
                                save_checkpoint(args.checkpoint_dir, accelerator, n_batches, best_val_loss)

                        if (n_steps - 1) % val_freq == 0:
                            if accelerator.is_main_process:
                                print(f'Running validation at step {n_steps}...')
                            with timer.time('validation'):
                                avg_val_loss = run_validation_resnet(student_policy, teacher_policy, high_val_dataloader, args, device, accelerator)
                            metrics_log.update({
                                "val_loss": avg_val_loss,
                            })


                            if avg_val_loss < best_val_loss:
                                best_val_loss = avg_val_loss
                                if accelerator.is_main_process:
                                    print(f'New best validation loss: {best_val_loss}, saving best val model weights...')
                                    state_dict = student_policy.state_dict()
                                    # remap the keys from module.* to *
                                    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                                    accelerator.save(state_dict, best_weights)
                                    # Also save json with the best val loss and the current n_steps and epoch
                                    best_metadata = {
                                        "best_val_loss": best_val_loss,
                                        "n_steps": n_steps,
                                        "epoch": n_steps / epoch_len,
                                    }
                                    metadata_path = args.out_weights.replace('.weights', '_best.json')
                                    with open(metadata_path, 'w') as f:
                                        json.dump(best_metadata, f)

                    if metrics_log:
                        metrics_log.update(timer.dict())
                        timer.reset()
                        accelerator.log(metrics_log)
                        if accelerator.is_main_process:
                            print(f'Metrics for step {n_steps}:')
                            print(f'\tCurr DateTime: {datetime.datetime.now()}')
                            for k, v in metrics_log.items():
                                print(f'\t{k}: {v}')


    if accelerator.is_main_process:
        print(f'Running validation at step {n_steps}...')
    val_loss = run_validation_resnet(student_policy, teacher_policy, high_val_dataloader, args, device, accelerator)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        if accelerator.is_main_process:
            print(f'New best validation loss: {best_val_loss}, saving best val model weights...')
            state_dict = student_policy.state_dict()
            # remap the keys from module.* to *
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
            accelerator.save(state_dict, best_weights)
            # Also save json with the best val loss and the current n_steps and epoch
            best_metadata = {
                "best_val_loss": best_val_loss,
                "n_steps": n_steps,
                "epoch": n_steps / epoch_len,
            }
            metadata_path = args.out_weights.replace('.weights', '_best.json')
            with open(metadata_path, 'w') as f:
                json.dump(best_metadata, f)


    accelerator.end_training()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sampling', type=str, default='seed0')
    parser.add_argument('--sampling_dir', type=str, default='data/samplings/')
    parser.add_argument('--data_limit', type=int, default=None)
    parser.add_argument('--val_every_nth', type=int, default=10)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--in_weights', type=str, default=None)

    parser.add_argument('--out_weights', type=str,
                        default='data/weights/steve1/trained_with_script.weights')

    parser.add_argument('--T', type=int, default=300)
    parser.add_argument('--p_uncond', type=float, default=0.1)
    parser.add_argument('--min_btwn_goals', type=int, default=15)
    parser.add_argument('--max_btwn_goals', type=int, default=100)

    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--trunc_t', type=int, default=10)
    parser.add_argument('--learning_rate', type=float, default=4e-5)
    parser.add_argument('--n_frames', type=int, default=100_000_000)
    parser.add_argument('--warmup_frames', type=int, default=10_000_000)
    parser.add_argument('--weight_decay', type=float, default=0.039428)
    parser.add_argument('--max_grad_norm', type=float, default=5.0)

    parser.add_argument('--log_freq', type=int, default=100)
    parser.add_argument('--save_checkpoint_freq', type=int, default=500)
    parser.add_argument('--val_freq', type=int, default=500)

    parser.add_argument('--checkpoint_dir', type=str,
                        default='data/training_checkpoint')

    parser.add_argument('--resolution', type=str, default='320x180')

    args = parser.parse_args()

    # Parse resolution
    width, height = map(int, args.resolution.split('x'))
    args.resolution = (width, height)

    main(args)
