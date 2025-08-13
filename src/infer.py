import os
import re
import json
import argparse
from tqdm import tqdm

from accelerate.logging import get_logger
from accelerate.utils import set_seed

import torch
from transformers import LogitsProcessor

from models import load_adaptor
from utils import setup_logger
from evaluate_datasets import EvalDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Infer")
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="The name of the datasets to use",
    )
    parser.add_argument(
        "--base_model_name_or_path",
        type=str,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=False,
    )
    parser.add_argument(
        "--adaptor_path",
        type=str,
        help="Path to peft model.",
        required=False,
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=4096,
        help="The maximum total sequence length (prompt+completion) of each training example.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--low_cpu_mem_usage",
        action="store_true",
        help=(
            "It is an option to create the model as an empty shell, then only materialize its parameters when the pretrained weights are loaded."
            "If passed, LLM loading time and RAM consumption will be benefited."
        ),
    )
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        help="method",
    )

    args = parser.parse_args()
    return args


class TreeNode:
    def __init__(self):
        self.child_list = {}


def construct_constrained_trie(tokenizer, docs):
    prefix = tokenizer.encode("<citation> a </citation>", add_special_tokens=False, verbose=False)[1:2]
    suffix = tokenizer.encode("<citation> a </citation>", add_special_tokens=False, verbose=False)[-2:]
    root = TreeNode()
    for doc in docs:
        tokenized_doc = tokenizer.encode(doc["text"].strip(), add_special_tokens=False, verbose=False)
        for i in range(len(tokenized_doc)):
            for j in range(i, len(tokenized_doc)):
                chain_to_add = prefix + tokenized_doc[i:j+1] + suffix
                cur_node = root
                for token_id in chain_to_add:
                    if token_id not in cur_node.child_list:
                        cur_node.child_list[token_id] = TreeNode()
                    cur_node = cur_node.child_list[token_id]
    return root


class ConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, docs, boc_token_id, eoc_token_id):
        self.trie = construct_constrained_trie(tokenizer, docs)
        self.boc_token_id = boc_token_id
        self.eoc_token_id = eoc_token_id
        self.citing = False
        self.cur_node = None
        self.tokenizer = tokenizer

    def __call__(self, input_ids, scores):
        # check wheather citing
        if input_ids[0, -1] == self.boc_token_id:
            self.citing = True
            self.cur_node = self.trie
        elif input_ids[0, -1] == self.eoc_token_id:
            self.citing = False
            self.cur_node = None
        # walking on trie
        elif self.citing == True:
            self.cur_node = self.cur_node.child_list[input_ids[0, -1].item()]

        # print(input_ids[0, -1].item(), self.tokenizer.convert_ids_to_tokens([input_ids[0, -1].item()])[0])

        # if citing, only child node is valid
        if self.citing:
            ret_scores = torch.full(scores.size(), float('-inf'), device=scores.device, dtype=scores.dtype)
            for token_id in self.cur_node.child_list:
                ret_scores[:, token_id] = scores[:, token_id]
            return ret_scores
        # if not, end_of_citing is invalid
        else:
            scores[:, self.eoc_token_id] = float("-inf")
            return scores
        

def convert_support_to_tag(text, docs):
    def split_support(text):
        parts = re.split(r'(<citation>.*?</citation>)', text)
        return [part for part in parts if part.strip()]
    
    splited_text = split_support(text)
    converted_text = ""

    for sentence in splited_text:
        if sentence.startswith('<citation>') and sentence.endswith('</citation>'):
            for idx, doc in enumerate(docs):
                if sentence[10:-11].strip() in doc["text"]:
                    converted_text += f"[{idx+1}]"
                    break
        else:
            converted_text += sentence.lstrip()

    return converted_text


def main():
    args = parse_args()

    setup_logger("logs/infer.log")
    logger = get_logger(__name__)
    # set seed
    if args.seed is not None:
        set_seed(args.seed)

    model_name = args.base_model_name_or_path.split("/")[-1]
    output_file_path = f"output/{args.dataset_name}/{model_name}_{args.method}.jsonl"
    output_dir = os.path.dirname(output_file_path)
    os.makedirs(output_dir, exist_ok=True)
    output_fd = open(output_file_path, "w")

    # load model
    tokenizer, model = load_adaptor(args)
    model = model.cuda()
    boc_token_id, eoc_token_id = tokenizer.convert_tokens_to_ids(["<citation>", "</citation>"])

    dataset = EvalDataset(args, tokenizer)

    for data in tqdm(dataset, ncols=80):
        constrained_logits_processor = ConstrainedLogitsProcessor(tokenizer, data["docs"], boc_token_id=boc_token_id, eoc_token_id=eoc_token_id)
        outputs = model.generate(
            torch.LongTensor([data["input_ids"]]).to(model.device),
            logits_processor=[constrained_logits_processor],
            max_new_tokens=300,
        )
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=False).split("Answer:")[-1].split("</s>")[0].strip()
        output_data = data["raw_data"]
        output_data["docs"] = output_data["docs"][:5]
        output_data["generated_answer_with_support"] = generated_text
        output_data["output"] = convert_support_to_tag(generated_text, data["docs"])

        output_fd.write(json.dumps(output_data, ensure_ascii=False)+'\n')

if __name__ == "__main__":
    main()
