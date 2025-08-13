import json
from random import random

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from accelerate.logging import get_logger

INSTRUCTION = {
    "short_form": "Extract the relevant content from the provided documents and then use the extracted content to provide a list of accurate answers for the given question. Always cite one and only one document for each answer. Separate answers by commas.",
    "long_form": "Extract the relevant content from the provided documents and then use the extracted content to guide answer generation and cite the sources properly."
}

QUESTION_PROMPT = "{instruction}\n\nQuestion: {question}\n\n{docs}\nAnswer:"

DOC_PROMPT = {
    "title": "Document [{idx}](Title: {title}): {content}\n",
    "notitle": "Document [{idx}]: {content}\n"
}

IGNORE_TOKEN_ID=-100

def save_mean(l):
    return sum(l) / max(1, len(l))

class Stage1DataBatch:
    def __init__(self, batch_data, args, tokenizer):
        self.data = batch_data
        self.args = args
        self.tokenizer = tokenizer

    def format_doc(self, docs):
        ret = ""
        for idx, doc in enumerate(docs):
            ret += DOC_PROMPT["notitle"].format(idx=idx+1, content=doc)
        return ret

    def format_answer(self, structed_answer_with_score):
        ret = ""
        last_len = 0
        for sent in structed_answer_with_score:
            scores = sent["scores"]
            if scores["support_first"] < scores["answer_first"]:
                sent["last_method"] = "support_first"
            elif scores["support_first"] > scores["answer_first"]:
                sent["last_method"] = "answer_first"
            elif random() < 0.5:
                sent["last_method"] = "support_first"
            else:
                sent["last_method"] = "answer_first"

            if sent["last_method"] == "support_first":
                sent_support_part = ""
                for support in sent["supports"]:
                    sent_support_part += f" <citation> {support} </citation>"
                new_len = len(self.tokenizer.encode(ret + sent_support_part, add_special_tokens=False, verbose=False))
                sent["support_len"] = new_len - last_len
                ret = ret + sent_support_part
                last_len = new_len
            if sent["text"][-1] in ".,!?;:":
                sent_answer_part = " " + sent["text"][:-1]
                new_len = len(self.tokenizer.encode(ret + sent_answer_part, add_special_tokens=False, verbose=False))
                sent["answer_len"] = -(new_len - last_len)
                ret = ret + sent_answer_part
                last_len = new_len
            else:
                sent_answer_part = " " + sent["text"]
                new_len = len(self.tokenizer.encode(ret + sent_answer_part, add_special_tokens=False, verbose=False))
                sent["answer_len"] = new_len - last_len
                ret = ret + sent_answer_part
                last_len = new_len
            if sent["last_method"] == "answer_first":
                sent_support_part = ""
                for support in sent["supports"]:
                    sent_support_part += f" <citation> {support} </citation>"
                new_len = len(self.tokenizer.encode(ret + sent_support_part, add_special_tokens=False, verbose=False))
                sent["support_len"] = new_len - last_len
                ret = ret + sent_support_part
                last_len = new_len
            if sent["text"][-1] in ".,!?;:":
                ret = ret + sent["text"][-1]
                last_len = len(self.tokenizer.encode(ret, add_special_tokens=False, verbose=False))
        return ret

    def process_data(self, data):
        formatted_docs = self.format_doc(data["references"])

        if data["dataset"] in ["ASQA", "ELI5", "NQ-long", "WEBGLM-QA"]:
            instruction = INSTRUCTION["long_form"]
        else:
            instruction = INSTRUCTION["short_form"]
        
        input_ids = []
        labels = []
        
        query = QUESTION_PROMPT.format(instruction=instruction, question=data["question"], docs=formatted_docs)
        query_tokens = [self.tokenizer.bos_token_id] + self.tokenizer.encode(query, add_special_tokens=False, verbose=False)
        input_ids.extend(query_tokens)
        labels.extend([IGNORE_TOKEN_ID] * len(query_tokens))        

        response_tokens = self.tokenizer.encode(self.format_answer(data["structed_answer"]), add_special_tokens=False, verbose=False) + [self.tokenizer.eos_token_id]
        input_ids.extend(response_tokens)
        labels.extend(response_tokens)
        
        input_ids = input_ids[:self.args.max_seq_length]
        labels = labels[:self.args.max_seq_length]
        return dict(
            input_ids=torch.LongTensor(input_ids),
            attention_mask=torch.LongTensor(input_ids).ne(self.tokenizer.pad_token_id),
            labels=torch.LongTensor(labels)
        )

    def get_data(self):
        batch_data = [self.process_data(data) for data in self.data]
        max_length = max([f["input_ids"].size(0) for f in batch_data])
        # print(max_length)
        max_length = 1024+256
        input_ids = torch.stack([F.pad(f["input_ids"][:max_length], (0, max(0, max_length-f["input_ids"].size(0))), value=self.tokenizer.pad_token_id) for f in batch_data])
        attention_mask = torch.stack([F.pad(f["attention_mask"][:max_length], (0, max(0, max_length-f["attention_mask"].size(0)))) for f in batch_data])
        return_dict = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }
        if "labels" in batch_data[0]:
            labels = torch.stack([F.pad(f["labels"][:max_length], (0, max(0, max_length-f["labels"].size(0))), value=IGNORE_TOKEN_ID) for f in batch_data]) 
            return_dict["labels"] = labels
        return return_dict

    def update_score(self, batch_labels, batch_logits):
        loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
        for data, labels, logits in zip(self.data, batch_labels, batch_logits):
            loss = loss_fct(logits[:-1], labels[1:]).tolist()

            formatted_docs = self.format_doc(data["references"])
            if data["dataset"] in ["ASQA", "ELI5", "NQ-long", "WEBGLM-QA"]:
                instruction = INSTRUCTION["long_form"]
            else:
                instruction = INSTRUCTION["short_form"]
            query = QUESTION_PROMPT.format(instruction=instruction, question=data["question"], docs=formatted_docs)
            prefix_len = 1 + len(self.tokenizer.encode(query, add_special_tokens=False, verbose=False))
            loss = loss[prefix_len-1:]

            # labels = labels.tolist()[prefix_len:]
            # print(self.tokenizer.decode([x for x in labels if x != -100]))
            # for sent in data["structed_answer"]:
            #     sent_len = sent["support_len"]
            #     if sent["answer_len"] > 0:
            #         sent_len += sent["answer_len"]
            #     else:
            #         sent_len += -sent["answer_len"] + 1
            #     if len(loss) < sent_len:
            #         break
            #     if sent["last_method"] == "support_first" and sent["support_len"]:
            #         print("SUPPORT: ", self.tokenizer.convert_ids_to_tokens(labels[:sent["support_len"]]))
            #         labels = labels[sent["support_len"]:]
            #     print("ANSWER: ", self.tokenizer.convert_ids_to_tokens(labels[:abs(sent["answer_len"])]))
            #     labels = labels[abs(sent["answer_len"]):]
            #     if sent["last_method"] == "answer_first" and sent["support_len"]:
            #         print("SUPPORT: ", self.tokenizer.convert_ids_to_tokens(labels[:sent["support_len"]]))
            #         labels = labels[sent["support_len"]:]
            #     if sent["answer_len"] < 0:
            #         print("ANSWER: ", self.tokenizer.convert_ids_to_tokens(labels[:1]))
            #         labels = labels[1:]
            # exit(0)   
            
            for sent in data["structed_answer"]:
                sent_len = sent["support_len"]
                if sent["answer_len"] > 0:
                    sent_len += sent["answer_len"]
                else:
                    sent_len += -sent["answer_len"] + 1
                if len(loss) < sent_len:
                    break
                if sent["last_method"] == "support_first":
                    support_score = save_mean(loss[:sent["support_len"]])
                    loss = loss[sent["support_len"]:]
                answer_scores = loss[:abs(sent["answer_len"])]
                loss = loss[abs(sent["answer_len"]):]
                if sent["last_method"] == "answer_first":
                    support_score = save_mean(loss[:sent["support_len"]])
                    loss = loss[sent["support_len"]:]
                if sent["answer_len"] < 0:
                    answer_scores.append(loss[0])
                    loss = loss[1:]
                answer_score = save_mean(answer_scores)
                score = support_score * answer_score
                if sent["last_method"] == "support_first":
                    sent["scores"]["support_first"] = score
                else:
                    sent["scores"]["answer_first"] = score


class Stage1Dataset(Dataset):
    def __init__(self, args, tokenizer) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.args = args
        self.dataset = []
        self.logger = get_logger(__name__)

        for dataset in args.dataset_names.split(","):
            for line in open(f"data/{dataset}/structed_filtered_support_train.jsonl"):
                data = json.loads(line)
                data["dataset"] = dataset
                for sent in data["structed_answer"]:
                    sent["scores"] = {
                        "support_first": 0,
                        "answer_first": 0,
                    }
                    sent["last_method"] = ""
                self.dataset.append(data)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]
    
    def collator(self, batch_data):
        return Stage1DataBatch(batch_data, self.args, self.tokenizer)


class Stage2prepareDataset(Dataset):
    def __init__(self, args, tokenizer) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.args = args

        self.dataset = []
        for line in open(f"data/{args.dataset_name}/structed_filtered_support_train.jsonl"):
            data = json.loads(line)
            self.dataset.append(data)


    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        raw_data = self.dataset[idx]
        ret = {
            "query": self.process_data(raw_data),
            "sents": raw_data["structed_answer"],
            "docs": raw_data["references"][:5],
            "raw_data": raw_data,
        }
        return ret
        
    def format_doc(self, docs):
        ret = ""
        for idx, doc in enumerate(docs):
            ret += DOC_PROMPT["notitle"].format(idx=idx+1, content=doc)
        return ret

    def process_data(self, data):
        formatted_docs = self.format_doc(data["references"][:5])

        if self.args.dataset_name in ["ASQA", "ELI5", "NQ-long", "WEBGLM-QA"]:
            instruction = INSTRUCTION["long_form"]
        else:
            instruction = INSTRUCTION["short_form"]

        query = QUESTION_PROMPT.format(instruction=instruction, question=data["question"], docs=formatted_docs)

        return query

class Stage2DPODataset(Dataset):
    def __init__(self, args, tokenizer) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.args = args
        self.dataset = []
        self.logger = get_logger(__name__)

        for dataset in args.dataset_names.split(","):
            for line in open(f"data/{dataset}/dpo_data.jsonl"):
                data = json.loads(line)
                data["dataset"] = dataset
                self.dataset.append(data)


    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.process_data(self.dataset[idx])
    
    def process_data(self, data):
        chosen_input_ids = []
        chosen_labels = []

        rejected_input_ids = []
        rejected_labels = []

        input_tokens = [self.tokenizer.bos_token_id] + self.tokenizer.encode(data["input"], add_special_tokens=False, verbose=False)
        chosen_input_ids.extend(input_tokens)
        chosen_labels.extend([IGNORE_TOKEN_ID] * len(input_tokens))
        rejected_input_ids.extend(input_tokens)
        rejected_labels.extend([IGNORE_TOKEN_ID] * len(input_tokens))

        response_tokens = self.tokenizer.encode(data["golden_support"], add_special_tokens=False, verbose=False) + [self.tokenizer.eos_token_id]
        chosen_input_ids.extend(response_tokens)
        chosen_labels.extend(response_tokens)
        
        response_tokens = self.tokenizer.encode(data["generated_support"], add_special_tokens=False, verbose=False) + [self.tokenizer.eos_token_id]
        rejected_input_ids.extend(response_tokens)
        rejected_labels.extend(response_tokens)
        

        chosen_input_ids = chosen_input_ids[:self.args.max_seq_length]
        chosen_labels = chosen_labels[:self.args.max_seq_length]
        rejected_input_ids = rejected_input_ids[:self.args.max_seq_length]
        rejected_labels = rejected_labels[:self.args.max_seq_length]
        
        return dict(
            chosen_input_ids=torch.LongTensor(chosen_input_ids),
            chosen_attention_mask=torch.LongTensor(chosen_input_ids).ne(self.tokenizer.pad_token_id),
            chosen_labels=torch.LongTensor(chosen_labels),
            rejected_input_ids=torch.LongTensor(rejected_input_ids),
            rejected_attention_mask=torch.LongTensor(rejected_input_ids).ne(self.tokenizer.pad_token_id),
            rejected_labels=torch.LongTensor(rejected_labels),
        )
    
    def collator(self, batch_data):
        # max_length = max([f["input_ids"].size(0) for f in batch_data])
        # print(max_length)
        max_length = 1024+256
        chosen_input_ids = torch.stack([F.pad(f["chosen_input_ids"][:max_length], (0, max(0, max_length-f["chosen_input_ids"].size(0))), value=self.tokenizer.pad_token_id) for f in batch_data])
        chosen_attention_mask = torch.stack([F.pad(f["chosen_attention_mask"][:max_length], (0, max(0, max_length-f["chosen_attention_mask"].size(0)))) for f in batch_data])
        chosen_labels = torch.stack([F.pad(f["chosen_labels"][:max_length], (0, max(0, max_length-f["chosen_labels"].size(0))), value=IGNORE_TOKEN_ID) for f in batch_data]) 
        
        rejected_input_ids = torch.stack([F.pad(f["rejected_input_ids"][:max_length], (0, max(0, max_length-f["rejected_input_ids"].size(0))), value=self.tokenizer.pad_token_id) for f in batch_data])
        rejected_attention_mask = torch.stack([F.pad(f["rejected_attention_mask"][:max_length], (0, max(0, max_length-f["rejected_attention_mask"].size(0)))) for f in batch_data])
        rejected_labels = torch.stack([F.pad(f["rejected_labels"][:max_length], (0, max(0, max_length-f["rejected_labels"].size(0))), value=IGNORE_TOKEN_ID) for f in batch_data]) 
        return_dict = {
            "chosen_input_ids": chosen_input_ids,
            "chosen_attention_mask": chosen_attention_mask,
            "chosen_labels": chosen_labels,
            "rejected_input_ids": rejected_input_ids,
            "rejected_attention_mask": rejected_attention_mask,
            "rejected_labels": rejected_labels,
        }
        return return_dict
