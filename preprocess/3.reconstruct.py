import re
import os
import copy
import json
import random
import string
import logging
import argparse
import numpy as np
from tqdm import tqdm

from nltk import sent_tokenize

from utils import setup_logger

def load_jsonlines(file):
    with open(file, 'r', encoding="utf8") as jsonl_f:
        lst = [json.loads(obj) for obj in jsonl_f]
    return lst


def add_prefix_to_filename(file_path, prefix="chatgpt_", new_ext=".jsonl"):
    # 获取文件目录、文件名和扩展名
    file_dir, file_name = os.path.split(file_path)
    file_base, file_ext = os.path.splitext(file_name)
    
    # 创建新的文件名和路径
    new_file_name = f"{prefix}{file_base}{new_ext}"
    new_file_path = os.path.join(file_dir, new_file_name)
    
    return new_file_path


def split_citation(text):
    parts = re.split(r'(\[\d+?\])', text)
    return [part for part in parts if part.strip()]

def split_support(text):
    parts = re.split(r'(<citation>.*?</citation>)', text)
    return [part for part in parts if part.strip()]

def reconstruct(answer):
    splited_answer = split_citation(answer["answer"])
    splited_support = split_support(answer["answer_with_rectified_support"])
    docs = answer["references"]
    structed_answer = []
    for golden_sent, generated_sent in zip(splited_answer, splited_support):
        golden_sent = golden_sent.strip()
        generated_sent = generated_sent.strip()
        if generated_sent.startswith("<citation>") and generated_sent.endswith("</citation>"):
            oridoc_index = int(golden_sent[1])
            assert generated_sent[10:-11].strip() in docs[oridoc_index-1], f"{generated_sent[10:-11]} notin {docs[oridoc_index-1]}"
            structed_answer[-1]["tags"].append(oridoc_index)
            structed_answer[-1]["supports"].append(generated_sent[10:-11].strip())
        else:
            assert golden_sent == generated_sent, f"{golden_sent} <> {generated_sent}"
            # if golden_sent[0] in string.punctuation:
            if golden_sent[0] in ".,!?;:":
                structed_answer[-1]["text"] += golden_sent[0]
                golden_sent = golden_sent[1:]
            sents = sent_tokenize(golden_sent)
            if len(sents) > 1:
                pre_sents = {
                    "text": "".join(sents[:-1]).strip(),
                    "tags": [],
                    "supports": [],
                }
                structed_answer.append(pre_sents)
            if len(sents):
                last_sent = {
                    "text": sents[-1].strip(),
                    "tags": [],
                    "supports": [],
                }
                structed_answer.append(last_sent)
            
    return structed_answer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_file', type=str)
    args = parser.parse_args()

    examples = load_jsonlines(args.input_file)

    output_file = add_prefix_to_filename(args.input_file, f"structed_", new_ext=".jsonl")
    output_fd = open(output_file, "w", encoding="utf8")

    for idx, example in enumerate(tqdm(examples, ncols=80)):
        structed_answer = reconstruct(example)
        example["structed_answer"] = structed_answer

        output_fd.write(json.dumps(example, ensure_ascii=False)+'\n')

if __name__ == "__main__":
    main()