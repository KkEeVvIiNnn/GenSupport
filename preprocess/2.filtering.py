import re
import os
import json
import copy
import random
import string
import argparse
from tqdm import tqdm

from nltk import sent_tokenize

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

from utils import setup_logger, get_max_memory, remove_citations


def load_jsonlines(file):
    with open(file, 'r', encoding="utf8") as jsonl_f:
        lst = [json.loads(obj) for obj in jsonl_f]
    return lst


def add_prefix_to_filename(file_path, prefix, new_ext=None):
    # 获取文件目录、文件名和扩展名
    file_dir, file_name = os.path.split(file_path)
    file_base, file_ext = os.path.splitext(file_name)
    
    # 创建新的文件名和路径
    if new_ext == None:
        new_ext = file_ext
    new_file_name = f"{prefix}{file_base}{new_ext}"
    new_file_path = os.path.join(file_dir, new_file_name)
    
    return new_file_path


def normalize_answer(s):
    def remove_articles(text, ori_idx):
        splited_text = re.split(r"\b(a|an|the)\b", text)
        ret_text = ""
        ret_ori_idx = []
        pre_cnt = 0
        for t in splited_text:
            if t not in ['a', 'an', 'the']:
                ret_text += t
                ret_ori_idx.extend(ori_idx[pre_cnt:pre_cnt+len(t)])
            pre_cnt += len(t)
        return ret_text, ret_ori_idx

    def white_space_fix(text, ori_idx):
        ret_text = ""
        ret_ori_idx = []
        pre_white_space = False
        for ch, idx in zip(text, ori_idx):
            if ch == " ":
                if pre_white_space:
                    continue
                pre_white_space = True
            else:
                pre_white_space = False
            ret_text += ch
            ret_ori_idx.append(idx)
        return ret_text, ret_ori_idx

    def remove_punc(text, ori_idx):
        exclude = set(string.punctuation)
        ret_text = ""
        ret_ori_idx = []
        for ch, idx in zip(text, ori_idx):
            if ch not in exclude:
                ret_text += ch
                ret_ori_idx.append(idx)
        return ret_text, ret_ori_idx

    def lower(text):
        return text.lower(), list(range(len(text)))

    return white_space_fix(*remove_articles(*remove_punc(*lower(s))))


def check_grounding(doc, grounding_text):
    normalize_doc, doc_idx = normalize_answer(doc)
    normalize_grounding, grounding_idx = normalize_answer(grounding_text)
    if normalize_grounding not in normalize_doc:
        return True, ""
    idx = normalize_doc.find(normalize_grounding)
    return False, doc[doc_idx[idx]:doc_idx[idx+len(normalize_grounding)-1]+1].strip()


def remove_citations(sent):
    return re.sub(r"\[\d+", "", re.sub(r" \[\d+", "", sent)).replace(" |", "").replace("]", "")


def split_citation(text):
    parts = re.split(r'(\[\d+?\])', text)
    return [part for part in parts if part.strip()]


def split_support(text):
    parts = re.split(r'(<citation>.*?</citation>)', text)
    return [part for part in parts if part.strip()]


def _run_nli_autoais(passage, claim):
    """
    Run inference for assessing AIS between a premise and hypothesis.
    Adapted from https://github.com/google-research-datasets/Attributed-QA/blob/main/evaluation.py
    """
    global autoais_model, autoais_tokenizer, cache_dir
    if autoais_model is None:
        autoais_model = AutoModelForSeq2SeqLM.from_pretrained(AUTOAIS_MODEL, torch_dtype=torch.bfloat16, max_memory=get_max_memory(), device_map="auto", cache_dir=cache_dir)
        autoais_tokenizer = AutoTokenizer.from_pretrained(AUTOAIS_MODEL, use_fast=False, cache_dir=cache_dir)

    input_text = "premise: {} hypothesis: {}".format(passage, claim)
    input_ids = autoais_tokenizer(input_text, return_tensors="pt").input_ids.to(autoais_model.device)
    with torch.inference_mode():
        outputs = autoais_model.generate(input_ids, max_new_tokens=10)
    result = autoais_tokenizer.decode(outputs[0], skip_special_tokens=True)
    inference = 1 if result == "1" else 0
    return inference


def check_nli(support_spans, claim):
    if not _run_nli_autoais('\n'.join([x.strip() for x in support_spans]), claim+'.'):
        # print(support_spans, claim)
        # exit(0)
        return False
    if len(support_spans) > 1:
        for support_span in support_spans:
            subset = copy.deepcopy(support_spans)
            subset.remove(support_span)
            if _run_nli_autoais('\n'.join(subset), claim):
                return False
    return True


AUTOAIS_MODEL="/data00/wei_xu/models/google--t5_xxl_true_nli_mixture"
global autoais_model, autoais_tokenizer, cache_dir
autoais_model, autoais_tokenizer = None, None
cache_dir = "/data00/wei_xu/models/"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_file', type=str)
    parser.add_argument("--debug", action="store_true", help="Quickly test a few examples for debug")
    args = parser.parse_args()

    examples = load_jsonlines(args.input_file)
    output_file = add_prefix_to_filename(args.input_file, f"filtered{'(debug)' if args.debug else ''}_", new_ext=".jsonl")
    
    if args.debug:
        NUM_DEBUG = 1
        examples = random.sample(examples, k=NUM_DEBUG)

    output_fd = open(output_file, "w", encoding="utf8")

    answer_content_inconsistancy, citation_flow_inconsistancy, citation_content_inconsistancy, citation_nli_inconsistancy = 0,0,0,0
    consist = 0
    pbar = tqdm(examples, ncols=80)
    for idx, example in enumerate(examples):
        splited_golden_answer = split_citation(example["answer"])
        splited_generated_answer = split_support(example["answer_with_support_raw"])
        rectified_generated_answer = ""
        # Step1: Check format inconsistancy
        inconsist = False
        for golden_sent, generated_sent in zip(splited_golden_answer, splited_generated_answer):
            if golden_sent.startswith('[') and golden_sent.endswith(']'):
                if not (generated_sent.startswith('<citation>') and generated_sent.endswith('</citation>')):
                    citation_flow_inconsistancy += 1
                    inconsist = True
                    break
                source_doc = example["references"][int(golden_sent[1:-1])-1]
                support_span = generated_sent[10:-11].strip()
                error, rectified_support_span = check_grounding(source_doc, support_span)
                if error:
                    citation_content_inconsistancy += 1
                    inconsist = True
                    break
                rectified_generated_answer += f"<citation> {rectified_support_span} </citation>"
            else:
                if golden_sent.strip() != generated_sent.strip():
                    answer_content_inconsistancy += 1
                    inconsist = True
                    break
                rectified_generated_answer += generated_sent
        if inconsist:
            pbar.update()
            pbar.set_postfix_str(f"{answer_content_inconsistancy} {citation_flow_inconsistancy} {citation_content_inconsistancy} {citation_nli_inconsistancy} {consist}")
            continue

        # Step2: Check nli inconsistancy
        support_spans = []
        target_claim = ""
        for generated_sent in splited_generated_answer:
            if generated_sent.startswith('<citation>') and generated_sent.endswith('</citation>'):
                support_spans.append(generated_sent[10:-11])
            else:
                if target_claim != "" and len(support_spans):
                    if not check_nli(support_spans, target_claim):
                        citation_nli_inconsistancy += 1
                        inconsist = True
                        break
                target_claim = sent_tokenize(generated_sent)[-1]
                support_spans = []
        if target_claim != "" and len(support_spans):
            if not check_nli(support_spans, target_claim):
                citation_nli_inconsistancy += 1
                inconsist = True

        if inconsist:
            pbar.update()
            pbar.set_postfix_str(f"{answer_content_inconsistancy} {citation_flow_inconsistancy} {citation_content_inconsistancy} {citation_nli_inconsistancy} {consist}")
            continue
        consist += 1
        example["answer_with_rectified_support"] = rectified_generated_answer
        output_fd.write(json.dumps(example, ensure_ascii=False)+'\n')
        pbar.update()
        pbar.set_postfix_str(f"{answer_content_inconsistancy} {citation_flow_inconsistancy} {citation_content_inconsistancy} {citation_nli_inconsistancy} {consist}")
            
    print(answer_content_inconsistancy, citation_flow_inconsistancy, citation_content_inconsistancy, citation_nli_inconsistancy)
    print(consist)

if __name__ == "__main__":
    main()
