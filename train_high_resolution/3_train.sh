# This will resume training if data/training_checkpoint is not empty. If you want to start from scratch, delete the directory.

RESOLUTION=${1:-256x144}

nohup accelerate launch --num_processes 4 --mixed_precision bf16 high_resolution/training/train.py \
--seed 42 \
--sampling neurips \
--sampling_dir data/sampling/ \
--val_every_nth 10 \
--num_workers 8 \
--action_path "data/weights/steve1/steve1.weights" \
--cnn_path "data/weights/trained/trained_cnn_best_256_144.weights" \
--out_weights data/weights/trained/trained_with_script.weights \
--trunc_t 64 \
--T 640 \
--batch_size 4 \
--gradient_accumulation_steps 12 \
--n_frames 150_000_000 \
--cnn_lr 5e-6 \
--transformer_lr 5e-6 \
--action_head_lr 5e-6 \
--warmup_frames 5_000_000 \
--p_uncond 0.1 \
--min_btwn_goals 15 \
--max_btwn_goals 200 \
--weight_decay 0.039428 \
--max_grad_norm 5.0 \
--log_freq 100 \
--save_checkpoint_freq 1000 \
--val_freq 1000 \
--checkpoint_dir data/training_checkpoint \
--resolution $RESOLUTION \
--hotbar_filter 0 \
> train.log 2>&1 &
