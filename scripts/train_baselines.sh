# CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
#     --mixed_precision bf16 \
#     --num_processes 2 \
#     --num_machines 1 \
#     --use_deepspeed \
#     --deepspeed_config_file scripts/stage2_no_offloading_accelerate.conf \
#     src/train_baselines.py \
#         --model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
#         --dataset_names WebGLM-QA \
#         --method support_first \
#         --use_lora \
#         --seed 2024 \
#         --logging_steps 1 \
#         --per_device_train_batch_size 2 \
#         --checkpointing_steps epoch \
#         --output_dir result/llama2-7b-chat/baseline_support_first

CUDA_VISIBLE_DEVICES=1,2 accelerate launch \
    --mixed_precision bf16 \
    --num_processes 2 \
    --num_machines 1 \
    --use_deepspeed \
    --deepspeed_config_file scripts/stage2_no_offloading_accelerate.conf \
    src/train_baselines.py \
        --model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --dataset_names WebGLM-QA,NQ-long,NQ-short \
        --method answer_first \
        --use_lora \
        --seed 2024 \
        --logging_steps 1 \
        --per_device_train_batch_size 2 \
        --num_train_epochs 5 \
        --output_dir result/llama2-7b-chat/baseline_answer_first_muldataset_5epoch