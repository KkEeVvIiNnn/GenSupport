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
from gens_datasets import Stage2prepareDataset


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
        tokenized_doc = tokenizer.encode(doc.strip(), add_special_tokens=False, verbose=False)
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

def save_mean(l):
    return sum(l) / max(1, len(l))

def main():
    args = parse_args()

    setup_logger("logs/stage2_prepare.log")
    logger = get_logger(__name__)
    # set seed
    if args.seed is not None:
        set_seed(args.seed)

    model_name = args.base_model_name_or_path.split("/")[-1]
    output_file_path = f"data/{args.dataset_name}/dpo_data.jsonl"
    output_dir = os.path.dirname(output_file_path)
    os.makedirs(output_dir, exist_ok=True)
    output_fd = open(output_file_path, "w")

    # load model
    tokenizer, model = load_adaptor(args)
    model = model.cuda()
    boc_token_id, eoc_token_id = tokenizer.convert_tokens_to_ids(["<citation>", "</citation>"])

    dataset = Stage2prepareDataset(args, tokenizer)

    loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
    for data in tqdm(dataset, ncols=80):
        last_input_str = data["query"]
        for sent in data["raw_data"]["structed_answer"]:
            if len(sent["tags"]) > 0:
                prefix_ids = tokenizer.encode(last_input_str, add_special_tokens=False, verbose=False)
                prefix_len = len(prefix_ids)
                # print(last_input_str) #
                # 判断 answer first or support first
                ## answer first
                # print("calc answer first") #
                if sent["text"][-1] in ".,!?;:":
                    answer_first_input_str = f"{last_input_str} {sent['text'][:-1]}"
                else:
                    answer_first_input_str = f"{last_input_str} {sent['text']}"
                
                input_ids = [tokenizer.bos_token_id] + tokenizer.encode(answer_first_input_str, add_special_tokens=False, verbose=False)
                answer_len = len(input_ids)

                for support in sent["supports"]:
                    answer_first_input_str += f" <citation> {support} </citation>"
                if sent["text"][-1] in ".,!?;:":
                    answer_first_input_str += sent["text"][-1]
                input_ids = [tokenizer.bos_token_id] + tokenizer.encode(answer_first_input_str, add_special_tokens=False, verbose=False)
                
                # print(len(input_ids))
                if len(input_ids) > 1024:
                    break
                input_ids = torch.LongTensor([input_ids]).to(model.device)
                outputs = model(input_ids=input_ids, use_cache=False)
                loss = loss_fct(outputs.logits[0,:-1], input_ids[0,1:]).tolist()

                answer_scores = loss[prefix_len-1:answer_len-1]
                # print("ANSWER: ", tokenizer.convert_ids_to_tokens(input_ids[0,prefix_len:answer_len])) #
                if sent["text"][-1] in ".,!?;:":
                    answer_scores.append(loss[-1])
                support_scores = loss[answer_len-1:]
                # print("SUPPORT: ", tokenizer.convert_ids_to_tokens(input_ids[0,answer_len:])) #
                if sent["text"][-1] in ".,!?;:":
                    support_scores = support_scores[:-1]
                answer_first_score = save_mean(answer_scores) * save_mean(support_scores)
                ## support score
                # print("calc support first") #
                support_first_input_str = last_input_str
                for support in sent["supports"]:
                    support_first_input_str += f" <citation> {support} </citation>"
                input_ids = [tokenizer.bos_token_id] + tokenizer.encode(support_first_input_str, add_special_tokens=False, verbose=False)
                support_len = len(input_ids)
                support_first_input_str += f" {sent['text']}"
                input_ids = [tokenizer.bos_token_id] + tokenizer.encode(support_first_input_str, add_special_tokens=False, verbose=False)
                
                # print(len(input_ids))
                if len(input_ids) > 1024:
                    break
                input_ids = torch.LongTensor([input_ids]).to(model.device)
                outputs = model(input_ids=input_ids, use_cache=False)
                loss = loss_fct(outputs.logits[0,:-1], input_ids[0,1:]).tolist()

                support_scores = loss[prefix_len-1:support_len-1]
                # print("SUPPORT: ", tokenizer.convert_ids_to_tokens(input_ids[0,prefix_len:support_len])) #
                answer_scores = loss[support_len-1:]
                # print("ANSWER: ", tokenizer.convert_ids_to_tokens(input_ids[0,support_len:])) #
                support_first_score = save_mean(answer_scores) * save_mean(support_scores)
                # print(answer_first_score, support_first_score) #
                # answer first 生成模型输出 support
                if answer_first_score < support_first_score:
                    input_str = f"{last_input_str} {sent['text']} <citation>"
                    input_ids = [tokenizer.bos_token_id] + tokenizer.encode(input_str, add_special_tokens=False, verbose=False)
                    constrained_logits_processor = ConstrainedLogitsProcessor(tokenizer, data["docs"], boc_token_id=boc_token_id, eoc_token_id=eoc_token_id)
                    print(len(input_ids))
                    outputs = model.generate(
                        torch.LongTensor([input_ids]).to(model.device),
                        logits_processor=[constrained_logits_processor],
                        max_new_tokens=256,
                    )
                    generated_text = tokenizer.decode(outputs[0,len(input_ids):], skip_special_tokens=False).split("</s>")[0].strip()
                    generated_words = generated_text.split(' ')
                    generated_support_words = []
                    closed = False
                    for word in generated_words:
                        if word == "</citation>" or word == "</citation>." or word == "</citation>," or word == "</citation>!" or word == "</citation>?" or word == "</citation>;" or word == "</citation>:":
                            word = "</citation>"
                            closed = True
                        elif word == "<citation>":
                            closed = False
                        else:
                            if closed:
                                break
                        generated_support_words.append(word)
                    # print(generated_support_words) #
                    while len(generated_support_words) and generated_support_words[-1] != "</citation>":
                        generated_support_words = generated_support_words[:-1]
                    generated_support = " <citation> " + " ".join(generated_support_words)
                    # 构造 preference pair
                    input_str = f"{last_input_str} {sent['text']}"
                    golden_support = ""
                    for support in sent["supports"]:
                        golden_support += f" <citation> {support} </citation>"
                    output_data = {
                        "input": input_str,
                        "golden_support": golden_support,
                        "generated_support": generated_support,
                    }
                    output_fd.write(json.dumps(output_data, ensure_ascii=False)+'\n')

                # 维护下一句 last_input_str
                if answer_first_score < support_first_score:
                    last_input_str = answer_first_input_str
                else:
                    last_input_str = support_first_input_str
            else:
                last_input_str += f" {sent['text']}"


if __name__ == "__main__":
    main()
