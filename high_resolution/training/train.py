import argparse
import json
import shutil
import time
from torch.utils.data import DataLoader
import torch.multiprocessing
import pickle
import gym
import torch
import numpy as np
from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
from accelerate.utils import set_seed
import os
from torch.optim.lr_scheduler import CosineAnnealingLR
from warmup_scheduler_pytorch import WarmUpScheduler
import wandb
import torch as th
import datetime
import math
import inspect

from high_resolution.data.minecraft_dataset import MinecraftDataset, load_sampling
from high_resolution.MineRLConditionalAgent import MineRLConditionalAgent
from high_resolution.helpers import object_to_torch_and_device, Timer
from high_resolution.VPT.lib.tree_util import tree_map

from accelerate.logging import get_logger

logger = get_logger(__name__, log_level="INFO")

# torch.multiprocessing.set_sharing_strategy('file_system')

def configure_optimizers(model, weight_decay, head_lr, cnn_lr, backbone_lr):
    """
    head_lr:     pi_head, value_head 用 (最も高い: 1e-4)
    cnn_lr:      img_process (CNN) 用 (中くらい: 1e-5)
    backbone_lr: recurrent_layer (Transformer) 用 (最も低い: 1e-6)
    """

    # 1. Weight Decayをかけるかどうかの判定 (既存ロジック)
    decay = set()
    no_decay = set()
    whitelist_weight_modules = (th.nn.Linear, th.nn.Conv2d)
    blacklist_weight_modules = (th.nn.LayerNorm, th.nn.Embedding, th.nn.GroupNorm)

    for mn, m in model.named_modules():
        for pn, p in m.named_parameters():
            fpn = '%s.%s' % (mn, pn) if mn else pn # full param name

            if pn.endswith('bias'):
                no_decay.add(fpn)
            elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                decay.add(fpn)
            elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                no_decay.add(fpn)
            else:
                decay.add(fpn)

    # 漏れたパラメータの救済 (一応残します)
    decay = decay - no_decay
    param_dict = {pn: p for pn, p in model.named_parameters()}

    # -----------------------------------------------------------
    # 2. パラメータごとに学習率を判定してグループ化
    # -----------------------------------------------------------

    optim_groups = []

    # 学習率を決定するヘルパー関数
    def get_lr(name):
        if "recurrent_layer" in name:
            return backbone_lr  # 脳 (Transformer) -> 1e-6
        elif "img_process" in name:
            return cnn_lr       # 目 (CNN) -> 1e-5
        else:
            # pi_head, value_head, その他すべて -> 1e-4
            return head_lr

    # Group A: Decayあり
    for pn in sorted(list(decay)):
        lr = get_lr(pn)
        optim_groups.append({
            "params": [param_dict[pn]],
            "weight_decay": weight_decay,
            "lr": lr
        })

    # Group B: Decayなし (Bias, LayerNormなど)
    for pn in sorted(list(no_decay)):
        lr = get_lr(pn)
        optim_groups.append({
            "params": [param_dict[pn]],
            "weight_decay": 0.0,
            "lr": lr
        })

    # Optimizer作成
    use_fused = 'fused' in inspect.signature(th.optim.AdamW).parameters
    print(f"using fused AdamW: {use_fused}")
    extra_args = dict(fused=True) if use_fused else dict()

    # ※ベースのlrは head_lr を渡しておきますが、groupsの設定が優先されます
    optimizer = th.optim.AdamW(optim_groups, lr=head_lr, **extra_args)

    return optimizer

def get_lr(args, num_frames_processed, base_lr):
    """
    base_lr: そのパラメータグループに設定された「最大」学習率
             (Headなら1e-4, Transformerなら1e-6 が渡ってくる)
    """
    min_lr = 0

    # 1) linear warmup for warmup_iters steps
    if num_frames_processed < args.warmup_frames:
        # warmup期間は 0 から base_lr に向かって直線的に増える
        return base_lr * num_frames_processed / args.warmup_frames

    # 2) if it > lr_decay_iters, return min learning rate
    if num_frames_processed > args.n_frames * 1.1:
        return min_lr

    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (num_frames_processed - args.warmup_frames) / (args.n_frames * 1.1 - args.warmup_frames)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1

    # base_lr を基準に減衰させる
    return min_lr + coeff * (base_lr - min_lr)

def load_model_parameters(path_to_model_file):
    agent_parameters = pickle.load(open(path_to_model_file, "rb"))
    policy_kwargs = agent_parameters["model"]["args"]["net"]["args"]
    pi_head_kwargs = agent_parameters["model"]["args"]["pi_head_opts"]
    pi_head_kwargs["temperature"] = float(pi_head_kwargs["temperature"])
    return policy_kwargs, pi_head_kwargs

def get_chunk(x, t, trunc_t):
    if isinstance(x, torch.Tensor):
        return x[:, t:t + trunc_t]
    else:
        return [y[t:t + trunc_t] for y in x]

def force_cudnn_initialization(device):
    s = 32
    torch.nn.functional.conv2d(torch.zeros(s, s, s, s, device=device), torch.zeros(s, s, s, s, device=device))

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

def get_wandb_id(checkpoint_dir):
    if not os.path.exists(os.path.join(checkpoint_dir, "wandb_id.txt")):
        wandb_id = wandb.util.generate_id()
        with open(os.path.join(checkpoint_dir, "wandb_id.txt"), "w") as f:
            f.write(wandb_id)
        return wandb_id
    with open(os.path.join(checkpoint_dir, "wandb_id.txt"), "r") as f:
        wandb_id = f.read()
    return wandb_id

def compute_gradient_l2_norm(model):
    """Compute the L2 norm of the gradients of the model parameters.

    Precondition: the model parameters must have gradients.
    """
    total_norm = 0
    for i, p in enumerate(model.parameters()):
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    return total_norm

def compute_weights_l2_norm(model):
    """Compute the L2 norm of the model parameters.

    Precondition: the model parameters must have gradients.
    """
    total_norm = 0
    for i, p in enumerate(model.parameters()):
        param_norm = p.data.norm(2)
        total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    return total_norm

def log_specific_weights(policy, metrics_log):
    # Accessing internal policy
    # policy is DDPPolicy, so policy.policy is MinecraftAgentPolicy
    agent_policy = policy.policy

    try:
        # net.img_process.cnn.stacks[-1].firstconv.layer.weight
        cnn_weight = agent_policy.net.img_process.cnn.stacks[-1].firstconv.layer.weight
        metrics_log["weights/img_process_cnn_last_firstconv"] = wandb.Histogram(cnn_weight.detach().cpu().numpy())
    except Exception as e:
        pass

    # 2.5 recurrent_layer (Transformer LAST block Q proj) - 出力に近い層の変化を確認するため追加
    try:
        # net.recurrent_layer.blocks[-1].r.orc_block.q_layer.weight
        q_proj_weight = agent_policy.net.recurrent_layer.blocks[-1].r.orc_block.q_layer.weight
        metrics_log["weights/recurrent_layer_last_q_proj"] = wandb.Histogram(q_proj_weight.detach().cpu().numpy())
    except Exception as e:
        pass

    # 3. pi_head (Camera head)
    try:
        # pi_head['camera'].linear_layer.weight
        camera_head_weight = agent_policy.pi_head['camera'].linear_layer.weight
        metrics_log["weights/pi_head_camera"] = wandb.Histogram(camera_head_weight.detach().cpu().numpy())
    except Exception as e:
        pass

    # 3.5 pi_head (Buttons head) - アクションヘッドのもう片方
    try:
        # pi_head['buttons'].linear_layer.weight
        buttons_head_weight = agent_policy.pi_head['buttons'].linear_layer.weight
        metrics_log["weights/pi_head_buttons"] = wandb.Histogram(buttons_head_weight.detach().cpu().numpy())
    except Exception as e:
        pass

    # 4. value_head
    try:
        # value_head.linear.weight
        value_head_weight = agent_policy.value_head.linear.weight
        metrics_log["weights/value_head"] = wandb.Histogram(value_head_weight.detach().cpu().numpy())
    except Exception as e:
        pass


class DDPPolicy(torch.nn.Module):

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs, agent_state, firsts, actions):
        """Wraps the policy method to be compatible with DDP"""
        bsz = firsts.shape[0]
        t = firsts.shape[1]
        if agent_state is None:
            agent_state = self.policy.initial_state(bsz)

        pi_distribution, _, new_agent_state = self.policy.get_output_for_observation(
            obs, agent_state, firsts
        )

        pi_distribution = tree_map(lambda x: x.view(bsz, t, -1), pi_distribution)

        log_prob = self.policy.get_logprob_of_action(pi_distribution, actions)

        # Calculate loss
        pi_loss = -log_prob.mean()

        return pi_loss, new_agent_state

def run_validation(policy, val_dataloader, args, device, accelerator):
    agent_state = None
    sum_loss = 0
    n_loss = 0

    val_batch = 0
    total_batch = len(val_dataloader)

    policy.eval()
    with th.no_grad():
        for obs, actions, firsts in val_dataloader:
            val_batch += 1
            T = firsts.shape[1]
            bsz = firsts.shape[0]
            # Chunk into TRUNC_T length sequences
            for t in range(0, T, args.trunc_t):
                # Get the next chunk of frames and actions
                obs_chunk = tree_map(lambda x: get_chunk(x, t, args.trunc_t), obs)
                actions_chunk = tree_map(lambda x: get_chunk(x, t, args.trunc_t), actions)
                firsts_chunk = firsts[:, t:t + args.trunc_t]

                # Convert to torch tensors
                obs_chunk = object_to_torch_and_device(obs_chunk, device)
                actions_chunk = object_to_torch_and_device(actions_chunk, device)
                actions_chunk = tree_map(lambda x: x[:, :, 0], actions_chunk)
                firsts_chunk = object_to_torch_and_device(firsts_chunk, device).view(bsz, args.trunc_t)

                loss, agent_state = policy(obs_chunk, agent_state, firsts_chunk, actions_chunk)

                loss = accelerator.gather(loss).mean()
                sum_loss += loss.item()
                n_loss += 1

            if accelerator.is_main_process:
                print(f"\tFinished validation batch {val_batch}/{total_batch} "
                      f"(bsz={bsz}, val_every_nth={args.val_every_nth})")

    avg_loss = sum_loss / n_loss
    return avg_loss

def load_cnn_weights(policy: th.nn.Module, path: str, device: th.device) -> th.nn.Module:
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
        else:
            # キー自体が現在のモデルにない場合
            print(f" - Extra key ignored: {k}")

    policy.load_state_dict(matched_weights, strict=False)

    return policy

def main(args):
    set_seed(args.seed)
    out_weights_dir = os.path.dirname(args.out_weights)
    os.makedirs(out_weights_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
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
    force_cudnn_initialization(device)

    # Load datasets
    if accelerator.is_main_process:
        print('Loading dataset...')

    train_episodes, val_episodes = load_sampling(args.sampling_dir, args.sampling)
    dataset = MinecraftDataset(train_episodes,
                               args.T,
                               args.min_btwn_goals,
                               args.max_btwn_goals,
                               args.p_uncond,
                               args.data_limit,
                               resolution=args.resolution,
                               hotbar_filter=args.hotbar_filter)
    if accelerator.is_main_process:
        print(f'Total frames in dataset: {dataset.get_total_frames():,}')
    val_dataset = MinecraftDataset(val_episodes,
                                   args.T,
                                   args.min_btwn_goals,
                                   args.max_btwn_goals,
                                   args.p_uncond,
                                   args.data_limit,
                                   every_nth=args.val_every_nth,
                                   resolution=args.resolution,
                                   hotbar_filter=False)

    if accelerator.is_main_process:
        print(f'Total frames in val dataset: {val_dataset.get_total_frames():,}')

    # Load model
    if accelerator.is_main_process:
        print('Loading model...')
    #agent_policy_kwargs, agent_pi_head_kwargs = load_model_parameters(args.in_model)
    #env = gym.make("MineRLBasaltFindCave-v0")
    #agent = MineRLConditionalAgent(env, device=device, policy_kwargs=agent_policy_kwargs,
    #                               pi_head_kwargs=agent_pi_head_kwargs)
    agent = MineRLConditionalAgent(env=None, device=device, policy_kwargs=None, pi_head_kwargs=None, resolution=args.resolution)
    if args.action_path is not None:
        agent.load_weights(args.action_path)
    if args.cnn_path is not None:
        agent.policy.net.img_process = load_cnn_weights(agent.policy.net.img_process, args.cnn_path, device)

    #env.close()

    policy = DDPPolicy(agent.policy)

    total_trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    if accelerator.is_main_process:
        # Format in millions (M) of parameters
        print(f"Total trainable parameters: {total_trainable_params / 1e6:.2f}M")

    # Setup optimizer
    optimizer = configure_optimizers(
        policy,
        weight_decay=args.weight_decay,
        head_lr=args.action_head_lr,
        cnn_lr=args.cnn_lr,
        backbone_lr=args.transformer_lr,
    )

    for param_group in optimizer.param_groups:
        param_group['initial_lr'] = param_group['lr']

    # Setup dataloaders
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, drop_last=True)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, drop_last=True)

    if accelerator.is_main_process:
        print('Preparing accelerator...')
    policy, optimizer, dataloader, val_dataloader = accelerator.prepare(policy, optimizer, dataloader, val_dataloader)

    # Set initial variables
    agent_state = None
    best_val_loss = np.inf

    # Set trn variables
    n_steps, n_batches, sum_loss, n_loss = 0, 0, 0, 0

    timer = Timer('timings')

    # Check if the checkpoint exists (args.checkpoint is empty folder)
    if args.checkpoint_dir:
        # check if n_batches.txt exists in that folder
        if os.path.exists(os.path.join(args.checkpoint_dir, "n_batches.txt")):
            if accelerator.is_main_process:
                print(f'Loading checkpoint from {args.checkpoint_dir}...')
            with accelerator.main_process_first():
                resume_to_n_batches, best_val_loss = resume_training(args.checkpoint_dir, accelerator)

            # Set all optimizer states to accelerator.device
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(accelerator.device)
        else:
            if accelerator.is_main_process:
                print(f'Checkpoint folder {args.checkpoint_dir} exists '
                      f'but no checkpoint found, starting from scratch...')
                # Save everything
                save_checkpoint(args.checkpoint_dir, accelerator, n_steps, best_val_loss)
            resume_to_n_batches = 0

    # weights pathの名前にargs.resolutionを追加
    best_weights = args.out_weights.replace('.weights', f'_{args.resolution[0]}x{args.resolution[1]}_best.weights')

    real_bsz = args.batch_size * accelerator.num_processes # accounting for parallelism
    epoch_len = len(dataloader) * (args.T // args.trunc_t)

    frames_per_step = args.trunc_t * real_bsz

    if accelerator.is_main_process:
        # This batch size is num frames per gradient step
        print(f'Batch size in frames: {frames_per_step * args.gradient_accumulation_steps:,}')

    val_freq = args.val_freq

    if accelerator.is_main_process:
        print(f'Starting training at {datetime.datetime.now()}...')

    # Accelerate will resume the dataloader RNG state from the last checkpoint
    # so we only need to skip batches for the current epoch
    # Here, we set n_steps to reflect that we are starting from the beginning of the epoch
    n_batches_per_epoch = len(dataloader)
    cur_epoch = resume_to_n_batches // n_batches_per_epoch

    remaining_batches_to_skip = resume_to_n_batches % n_batches_per_epoch
    n_batches = resume_to_n_batches
    if remaining_batches_to_skip == 0:
        epoch_dataloader = dataloader
    else:
        epoch_dataloader = accelerator.skip_first_batches(dataloader, remaining_batches_to_skip)
        n_steps = resume_to_n_batches * (args.T // args.trunc_t)
        if accelerator.is_main_process:
            print(f'Skipped to epoch {cur_epoch} using the RNG state from the checkpoint...')
            print(f'Skipping {remaining_batches_to_skip:,} steps in this epoch to get to step {n_steps:,}...')

    end_training = False
    while n_steps * frames_per_step < args.n_frames and not end_training:
        policy.train()
        for obs, actions, firsts in timer.time_iter(epoch_dataloader, 'dataloader'):
            n_batches += 1
            # Check if reached max frames
            if n_steps * frames_per_step >= args.n_frames:
                end_training = True
                break

            T = firsts.shape[1]
            assert T == args.T
            bsz = firsts.shape[0]
            timer.throughput('frames', T * real_bsz)
            # Chunk into TRUNC_T length sequences
            for t in range(0, T, args.trunc_t):
                with accelerator.accumulate(policy):
                    num_frames_processed = n_steps * frames_per_step

                    for param_group in optimizer.param_groups:
                        base_lr = param_group['initial_lr']

                        # 2. その base_lr に基づいて、今の瞬間のLRを計算
                        current_lr = get_lr(args, num_frames_processed, base_lr)

                        # 3. Optimizerに適用
                        param_group['lr'] = current_lr

                    metrics_log = {}

                    with timer.time('data prep'):
                        # Get the next chunk of frames and actions
                        obs_chunk = tree_map(lambda x: get_chunk(x, t, args.trunc_t), obs)
                        actions_chunk = tree_map(lambda x: get_chunk(x, t, args.trunc_t), actions)
                        firsts_chunk = firsts[:, t:t + args.trunc_t]

                        # Convert to torch tensors
                        obs_chunk = object_to_torch_and_device(obs_chunk, device)
                        actions_chunk = object_to_torch_and_device(actions_chunk, device)
                        actions_chunk = tree_map(lambda x: x[:, :, 0], actions_chunk)
                        firsts_chunk = object_to_torch_and_device(firsts_chunk, device).view(bsz, args.trunc_t)

                    with timer.time('train forward'):
                        loss, new_agent_state = policy(obs_chunk, agent_state, firsts_chunk, actions_chunk)

                    # Backprop
                    with timer.time('train backward'):
                        optimizer.zero_grad()
                        accelerator.backward(loss)

                    with timer.time('train clip grad'):
                        accelerator.clip_grad_norm_(policy.parameters(), args.max_grad_norm)

                    with timer.time('train optimizer step'):
                        optimizer.step()

                    # Update agent state
                    agent_state = tree_map(lambda x: x.detach(), new_agent_state)

                    n_steps += 1
                    sum_loss += loss.item()
                    n_loss += 1

                    # Log training metrics when log_freq is reached or when validation is performed
                    if (n_steps - 1) % args.log_freq == 0 or (n_steps - 1) % val_freq == 0:
                        avg_loss = sum_loss / n_loss

                        cur_learning_rate = optimizer.param_groups[0]['lr']
                        # Extend accelerator_log with training metrics
                        metrics_log.update({
                            "loss": avg_loss,
                            "step": n_steps,
                            "processed_frames": n_steps * frames_per_step,
                            "epoch": n_steps / epoch_len,
                            "learning_rate": cur_learning_rate,
                            "grad_l2_norm": compute_gradient_l2_norm(policy),
                            "weights_l2_norm": compute_weights_l2_norm(policy),
                        })

                        # Add specific weights logging
                        log_specific_weights(accelerator.unwrap_model(policy), metrics_log)

                        sum_loss = 0
                        n_loss = 0

                    # Run validation code every val_freq trn steps
                    if (n_steps - 1) % val_freq == 0:
                        if accelerator.is_main_process:
                            print(f'Running validation at step {n_steps}...')
                        with timer.time('validation'):
                            val_loss = run_validation(policy, val_dataloader, args, device, accelerator)
                        metrics_log.update({
                            "val_loss": val_loss,
                        })

                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            if accelerator.is_main_process:
                                print(f'New best validation loss: {best_val_loss}, saving best val model weights...')
                                state_dict = policy.state_dict()
                                state_dict = {k.replace("module.policy.", ""): v for k, v in state_dict.items()}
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
    with timer.time('validation'):
        val_loss = run_validation(policy, val_dataloader, args, device, accelerator)
    metrics_log.update({
        "val_loss": val_loss,
    })

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        if accelerator.is_main_process:
            print(f'New best validation loss: {best_val_loss}, saving best val model weights...')
            state_dict = policy.state_dict()
            state_dict = {k.replace("module.policy.", ""): v for k, v in state_dict.items()}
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
    parser.add_argument('--action_path', type=str, default=None)
    parser.add_argument('--cnn_path', type=str, default=None)

    parser.add_argument('--out_weights', type=str,
                        default='data/weights/steve1/trained_with_script.weights')

    parser.add_argument('--T', type=int, default=300)
    parser.add_argument('--p_uncond', type=float, default=0.1)
    parser.add_argument('--min_btwn_goals', type=int, default=15)
    parser.add_argument('--max_btwn_goals', type=int, default=100)

    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--trunc_t', type=int, default=10)
    parser.add_argument('--cnn_lr', type=float, default=4e-5)
    parser.add_argument('--transformer_lr', type=float, default=4e-6)
    parser.add_argument('--action_head_lr', type=float, default=1e-4)
    parser.add_argument('--n_frames', type=int, default=100_000_000)
    parser.add_argument('--warmup_frames', type=int, default=10_000_000)
    parser.add_argument('--weight_decay', type=float, default=0.039428)
    parser.add_argument('--max_grad_norm', type=float, default=5.0)

    parser.add_argument('--log_freq', type=int, default=100)
    parser.add_argument('--save_checkpoint_freq', type=int, default=500)
    parser.add_argument('--val_freq', type=int, default=500)

    parser.add_argument('--checkpoint_dir', type=str, default='data/training_checkpoint')

    parser.add_argument('--resolution', type=str, default='320x180')
    parser.add_argument('--hotbar_filter', type=int, default=0)

    args = parser.parse_args()

    # Parse resolution
    width, height = map(int, args.resolution.split('x'))
    args.resolution = (width, height)
    args.hotbar_filter = bool(args.hotbar_filter)

    main(args)
