export CUDA_LAUNCH_BLOCKING=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Default resolution
RESOLUTION=${1:-256x144}


nohup accelerate launch --num_processes 4 --mixed_precision bf16 train_resnet.py \
--seed 42 \
--sampling neurips \
--sampling_dir data/sampling/ \
--val_every_nth 10 \
--num_workers 8 \
--in_weights data/weights/steve1/steve1.weights \
--out_weights data/weights/cnn/trained_cnn.weights \
--trunc_t 64 \
--T 640 \
--batch_size 4 \
--gradient_accumulation_steps 12 \
--n_frames 50_000_000 \
--learning_rate 1e-3 \
--warmup_frames 10_000_000 \
--p_uncond 0.1 \
--min_btwn_goals 15 \
--max_btwn_goals 200 \
--weight_decay 0.039428 \
--max_grad_norm 5.0 \
--log_freq 100 \
--save_checkpoint_freq 500 \
--val_freq 1000 \
--checkpoint_dir data/training_checkpoint_cnn \
--resolution $RESOLUTION \
> train_cnn.log 2>&1 &
