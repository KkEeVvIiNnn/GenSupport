sleep 130 && CUDA_VISIBLE_DEVICES=1 python src/infer.py \
        --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/stage1_muldataset_5epoch \
        --dataset_name ASQA \
        --method stage1_muldataset_5_epoch_new

CUDA_VISIBLE_DEVICES=1 python src/infer.py \
        --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/stage1_muldataset_5epoch \
        --dataset_name ELI5 \
        --method stage1_muldataset_5_epoch_new

CUDA_VISIBLE_DEVICES=0 python src/infer.py \
        --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
        --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/stage1_muldataset_5epoch \
        --dataset_name QAMPARI \
        --method stage1_muldataset_5_epoch_new