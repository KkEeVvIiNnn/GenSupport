
# CUDA_VISIBLE_DEVICES=0 python src/infer.py \
#         --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
#         --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/baseline_support_first \
#         --dataset_name ELI5 \
#         --method support_first

# CUDA_VISIBLE_DEVICES=1 python src/infer.py \
#         --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
#         --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/baseline_answer_first \
#         --dataset_name ASQA \
#         --method answer_first_new

CUDA_VISIBLE_DEVICES=0 python src/infer.py \
        --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/baseline_support_first_muldataset_5epoch \
        --dataset_name ELI5 \
        --method support_first_muldataset_5_epoch

CUDA_VISIBLE_DEVICES=1 python src/infer.py \
        --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/baseline_answer_first_muldataset_5epoch \
        --dataset_name ASQA \
        --method answer_first_muldataset_5_epoch

CUDA_VISIBLE_DEVICES=2 python src/infer.py \
        --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/baseline_answer_first_muldataset_5epoch \
        --dataset_name ELI5 \
        --method answer_first_muldataset_5_epoch

CUDA_VISIBLE_DEVICES=0 python src/infer.py \
        --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/baseline_answer_first_muldataset_5epoch \
        --dataset_name ELI5 \
        --method answer_first_muldataset_5_epoch