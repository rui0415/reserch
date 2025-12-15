# This will download the dataset from OpenAI to a local directory and convert it to the format used by the code.

OUTPUT_DIR_CONTRACTOR=data/dataset_contractor/
# IMPORTANT: Increase the value of N_EPISODES_CONTRACTOR if you want to
# download more contractor episodes from the publicly available VPT dataset.
N_EPISODES_CONTRACTOR=5000
START_EPISODE=2000
REMAINING_EPISODES=$((N_EPISODES_CONTRACTOR - START_EPISODE))
BATCH_SIZE=64
NUM_WORKERS=5
export CUDA_VISIBLE_DEVICES=0,1

#python high_resolution/data/generation/convert_from_contractor.py \
#--batch_size $BATCH_SIZE \
#--num_episodes $N_EPISODES_CONTRACTOR \
#--worker_id 0 \
#--output_dir $OUTPUT_DIR_CONTRACTOR \
#--index 6.x

#python high_resolution/data/generation/convert_from_contractor.py \
#--batch_size $BATCH_SIZE \
#--num_episodes $N_EPISODES_CONTRACTOR \
#--worker_id 0 \
#--output_dir $OUTPUT_DIR_CONTRACTOR \
#--index 7.x

#python high_resolution/data/generation/convert_from_contractor.py \
#--batch_size $BATCH_SIZE \
#--num_episodes $N_EPISODES_CONTRACTOR \
#--worker_id 0 \
#--output_dir $OUTPUT_DIR_CONTRACTOR \
#--index 8.x

#python high_resolution/data/generation/convert_from_contractor.py \
#--batch_size $BATCH_SIZE \
#--num_episodes $N_EPISODES_CONTRACTOR \
#--worker_id 0 \
#--output_dir $OUTPUT_DIR_CONTRACTOR \
#--index 9.x

EPISODES_PER_WORKER=$((REMAINING_EPISODES / NUM_WORKERS))

for ((i=0; i<NUM_WORKERS; i++)); do
    nohup python high_resolution/data/generation/convert_from_contractor.py \
    --batch_size $BATCH_SIZE \
    --num_episodes $EPISODES_PER_WORKER \
    --worker_id $i \
    --global_start_idx $START_EPISODE \
    --output_dir $OUTPUT_DIR_CONTRACTOR \
    --index 10.x > "download_log_worker_${i}.txt" 2>&1 &
done
wait


# This will generate mixed agent episodes in the format used by the code.

#OUTPUT_DIR_MIXED_AGENTS=data/dataset_mixed_agents/
#N_EPISODES_MIXED_AGENTS=5

#python high_resolution/data/generation/gen_mixed_agents.py \
#--output_dir $OUTPUT_DIR_MIXED_AGENTS \
#--max_timesteps 7200 \
#--min_timesteps 1000 \
#--switch_agent_prob 0.001 \
#--perform_spin_prob 0.00133 \
#--batch_size 4 \
#--num_episodes $N_EPISODES_MIXED_AGENTS
