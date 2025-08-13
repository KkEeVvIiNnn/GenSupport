CUDA_VISIBLE_DEVICES=1 python src/infer.py \
    --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
    --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/baseline_support_first_muldataset \
    --dataset_name QAMPARI \
    --method support_first_muldataset_2_epoch

CUDA_VISIBLE_DEVICES=1 python src/infer.py \
    --base_model_name_or_path /data00/wei_xu/models/llama2-7b-chat \
    --adaptor_path /data00/wei_xu/RAG_project/GenSupport/result/llama2-7b-chat/baseline_answer_first_muldataset \
    --dataset_name QAMPARI \
    --method answer_first_muldataset_2_epoch

# cd /data00/wei_xu/RAG_project/ALCE

# CUDA_VISIBLE_DEVICES=0 python eval.py --f /data00/wei_xu/RAG_project/GenSupport/output/ASQA/llama2-7b-chat_support_first_muldataset_5_epoch.jsonl --citations --mauve
# CUDA_VISIBLE_DEVICES=1,2 python eval.py --f /data00/wei_xu/RAG_project/GenSupport/output/ASQA/llama2-7b-chat_support_first_muldataset_2_epoch.jsonl --citations --mauve

# CUDA_VISIBLE_DEVICES=1 python eval.py --f /data00/wei_xu/RAG_project/GenSupport/output/ELI5/llama2-7b-chat_answer_first_muldataset_2_epoch.jsonl --citations --claims_nli --mauve
# CUDA_VISIBLE_DEVICES=0,2 python eval.py --f /data00/wei_xu/RAG_project/GenSupport/output/ELI5/llama2-7b-chat_support_first_muldataset_2_epoch.jsonl --citations --claims_nli --mauve


CUDA_VISIBLE_DEVICES=0 python eval.py --f /data00/wei_xu/RAG_project/GenSupport/output/ELI5/llama2-7b-chat_support_first_muldataset_5_epoch.jsonl --citations --claims_nli --mauve
CUDA_VISIBLE_DEVICES=2 python eval.py --f /data00/wei_xu/RAG_project/GenSupport/output/ELI5/llama2-7b-chat_answer_first_muldataset_5_epoch.jsonl --citations --claims_nli --mauve

CUDA_VISIBLE_DEVICES=1 python eval.py --f /data00/wei_xu/RAG_project/GenSupport/output/ASQA/llama2-7b-chat_answer_first_muldataset_5_epoch.jsonl --citations --mauve

CUDA_VISIBLE_DEVICES=0 python eval.py --f /data00/wei_xu/RAG_project/GenSupport/output/QAMPARI/llama2-7b-chat_answer_first_muldataset_5_epoch.jsonl --citations