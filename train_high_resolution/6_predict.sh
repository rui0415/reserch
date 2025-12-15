#!/bin/bash
#--cnn_path "data/weights/trained/256_256_mse_cos.weights" \
#--cnn_path "data/weights/trained/320_180.weights" \
#--trained_path "data/weights/trained/trained_with_script_256x256_best.weights" \
#--cnn_path "data/weights/trained/best_256x144.weights" \
#--inventory '{"0": {"type": "spruce_log", "quantity": 10}}' \

export PYTHON_LOG_LEVEL=ERROR
RESOLUTION=${1:-256x144}
GPU_ID=${2:-1}

# Set GPU if specified
if [ -n "$GPU_ID" ]; then
  export CUDA_VISIBLE_DEVICES=$GPU_ID
  echo "Using GPU: $GPU_ID"
else
  echo "Using all available GPUs"
fi

python make_video.py \
  --goal "equip a wooden axe, collect wood" \
  --llm_path "Qwen/Qwen3-VL-8B-Instruct" \
  --action_path "data/weights/steve1/steve1.weights" \
  --cnn_path "data/weights/trained/trained_cnn_best_256_144.weights" \
  --API_URL_VLM "http://192.168.1.101:8000/v1" \
  --seed 42 \
  --inventory '{"0": {"type": "apple", "quantity": 10}, "1": {"type": "wooden_axe", "quantity": 1}, "2": {"type": "wooden_pickaxe", "quantity": 1}, "3": {"type": "spruce_log", "quantity": 10}}' \
  --cond_scale 4.0 \
  --max_steps 200 \
  --resolution $RESOLUTION \
  --is_comparison True
