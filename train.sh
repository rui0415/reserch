ps  -elf | grep 'multiprocess' | awk '{print $4}' | xargs kill -9
pkill -9 python
pkill -9 java
ray stop --force
rm -rf output logs wandb

rm -f /tmp/.X4-lock
Xvfb :4 -maxclients 1024 &
export DISPLAY=:4
export CUDA_VISIBLE_DEVICES=0,1
export RAY_TRAIN_WORKER_GROUP_START_TIMEOUT_S=180
export MINESTUDIO_DIR=/root/minestudio/tmp/MineStudio
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RAY_PDB=1 RAY_memory_monitor_refresh_ms=0 ray start --head --resources='{"database": 10000, "rollout_workers": 4, "wandb": 1}' --port 9899 --temp-dir=/root/minestudio/ray_temp
nohup python rl_train.py > rl_train.log 2>&1 &
