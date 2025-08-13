CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
    --mixed_precision bf16 \
    --num_processes 2 \
    --num_machines 1 \
    --use_deepspeed \
    --deepspeed_config_file scripts/stage2_no_offloading_accelerate.conf \
    src/stage1.py \
        --model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --dataset_names WebGLM-QA_half,NQ-long_half,NQ-short \
        --use_lora \
        --seed 2024 \
        --logging_steps 1 \
        --per_device_train_batch_size 2 \
        --num_train_epochs 5 \
        --output_dir result/llama2-7b-chat/stage2_warmup_muldataset_5epoch

CUDA_VISIBLE_DEVICES=0 python src/stage2_prepare.py \
        --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/stage2_warmup_muldataset_5epoch \
        --dataset_name WebGLM-QA_half2

CUDA_VISIBLE_DEVICES=0 accelerate launch \
    --mixed_precision bf16 \
    --num_processes 1 \
    --num_machines 1 \
    --use_deepspeed \
    --deepspeed_config_file scripts/stage2_no_offloading_accelerate.conf \
    src/stage2_dpo.py \
        --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/stage2_warmup_muldataset_5epoch \
        --dataset_names WebGLM-QA_half2,NQ-long_half2 \
        --use_lora \
        --seed 2024 \
        --logging_steps 1 \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 1 \
        --num_train_epochs 2 \
        --output_dir result/llama2-7b-chat/stage2_dpo_muldataset_2epoch_1card


CUDA_VISIBLE_DEVICES=0 python src/infer.py \
        --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/stage2_dpo_muldataset_2epoch_1card \
        --dataset_name ELI5 \
        --method stage2_dpo_muldataset_2epoch_1card

CUDA_VISIBLE_DEVICES=1 python eval.py --f /data00/wei_xu/RAG_project/GenSupport/output/ASQA/llama2-7b-chat_stage2_dpo_muldataset_2epoch_1card.jsonl --citations --mauve

CUDA_VISIBLE_DEVICES=0 python eval.py --f /data00/wei_xu/RAG_project/GenSupport/output/ELI5/llama2-7b-chat_answer_first_muldataset_5_epoch.jsonl --citations --claims_nli --mauve
