from accelerate.logging import get_logger

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaTokenizer,
    LlamaTokenizerFast,
    SchedulerType,
    DataCollatorForSeq2Seq,
    get_scheduler,
    GPTNeoXTokenizerFast,
    GPT2Tokenizer,
    OPTForCausalLM
)

from peft import LoraConfig, TaskType, PeftModel, get_peft_model

def load_model(args):
    config = AutoConfig.from_pretrained(args.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        from_tf=bool(".ckpt" in args.model_name_or_path),
        config=config,
        low_cpu_mem_usage=args.low_cpu_mem_usage,
    )
    special_token_dict = {
        "additional_special_tokens": ["<citation>", "</citation>"]
    }
    special_token_dict["bos_token"] = "<s>"
    special_token_dict["eos_token"] = "</s>"
    special_token_dict["unk_token"] = "<unk>"
    special_token_dict["pad_token"] = "<pad>"
    num_added_tokens = tokenizer.add_special_tokens(special_token_dict)
    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))

    logger = get_logger(__name__)
    if args.use_lora:
        logger.info("Initializing LORA model...")
        modules_to_save = ["embed_tokens", "lm_head"]
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM, 
            inference_mode=False, 
            r=args.lora_rank, 
            modules_to_save=modules_to_save,
            target_modules=["embed_tokens", "lm_head", "q_proj", "k_proj", "v_proj", "o_proj"],
            lora_alpha=args.lora_alpha, 
            lora_dropout=args.lora_dropout
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    return tokenizer, model


def load_adaptor(args):
    config = AutoConfig.from_pretrained(args.base_model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name_or_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_name_or_path,
        from_tf=bool(".ckpt" in args.base_model_name_or_path),
        config=config,
        low_cpu_mem_usage=args.low_cpu_mem_usage,
    )
    special_token_dict = {
        "additional_special_tokens": ["<citation>", "</citation>"]
    }
    special_token_dict["bos_token"] = "<s>"
    special_token_dict["eos_token"] = "</s>"
    special_token_dict["unk_token"] = "<unk>"
    special_token_dict["pad_token"] = "<pad>"
    num_added_tokens = tokenizer.add_special_tokens(special_token_dict)
    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))

    logger = get_logger(__name__)
    peft_model = PeftModel.from_pretrained(model, args.adaptor_path)
    
    return tokenizer, peft_model