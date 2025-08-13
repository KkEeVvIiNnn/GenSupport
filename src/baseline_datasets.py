import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from accelerate.logging import get_logger

INSTRUCTION = {
    "short_form": "Extract the relevant content from the provided documents and then use the extracted content to provide a list of accurate answers for the given question. Always cite one and only one document for each answer. Separate answers by commas.",
    "long_form": "Extract the relevant content from the provided documents and then use the extracted content to guide answer generation and cite the sources properly."
}

QUESTION_PROMPT = "{instruction}\n\nQuestion: {question}\n\n{docs}\nAnswer: "

DOC_PROMPT = {
    "title": "Document [{idx}](Title: {title}): {content}\n",
    "notitle": "Document [{idx}]: {content}\n"
}

IGNORE_TOKEN_ID=-100

class BaselineDataset(Dataset):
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
                self.dataset.append(data)


    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        raw_data = self.dataset[idx]
        tokenized_data = self.process_data(raw_data)
        ret = {
            "input_ids": tokenized_data["input_ids"],
            "attention_mask": tokenized_data["attention_mask"],
            "labels": tokenized_data["labels"],
            "dataset": raw_data["dataset"],
        }
        return ret
        
    def format_doc(self, docs):
        ret = ""
        for idx, doc in enumerate(docs):
            ret += DOC_PROMPT["notitle"].format(idx=idx+1, content=doc)
        return ret

    def format_answer(self, structed_answer):
        ret = ""
        for sent in structed_answer:
            if self.args.method == "support_first":
                for support in sent["supports"]:
                    ret += f" <citation> {support} </citation>"
            if sent["text"][-1] in ".,!?;:":
                ret += " " + sent["text"][:-1]
            else:
                ret += sent["text"]
            if self.args.method == "answer_first":
                for support in sent["supports"]:
                    ret += f" <citation> {support} </citation>"
            if sent["text"][-1] in ".,!?;:":
                ret += sent["text"][-1]
        return ret.strip()

    def process_data(self, data):
        formatted_docs = self.format_doc(data["references"])

        if data["dataset"] in ["ASQA", "ELI5", "NQ-long", "WEBGLM-QA"]:
            instruction = INSTRUCTION["long_form"]
        else:
            instruction = INSTRUCTION["short_form"]
        query = QUESTION_PROMPT.format(instruction=instruction, question=data["question"], docs=formatted_docs)
        response = self.format_answer(data["structed_answer"])


        input_ids = []
        labels = []

        query_tokens = [self.tokenizer.bos_token_id] + self.tokenizer.encode(query, add_special_tokens=False, verbose=False)
        input_ids.extend(query_tokens)
        labels.extend([IGNORE_TOKEN_ID] * len(query_tokens))
        response_tokens = self.tokenizer.encode(response, add_special_tokens=False, verbose=False) + [self.tokenizer.eos_token_id]
        input_ids.extend(response_tokens)
        labels.extend(response_tokens)
        input_ids = input_ids[:self.args.max_seq_length]
        labels = labels[:self.args.max_seq_length]
        self.logger.info(f"{query}{response}\n{len(input_ids)}", main_process_only=False)
        return dict(
            input_ids=torch.LongTensor(input_ids),
            attention_mask=torch.LongTensor(input_ids).ne(self.tokenizer.pad_token_id),
            labels=torch.LongTensor(labels)
        )
    
    def collator(self, batch_data):
        # max_length = max([f["input_ids"].size(0) for f in batch_data])
        # print(max_length)
        max_length = 1536
        input_ids = torch.stack([F.pad(f["input_ids"][:max_length], (0, max(0, max_length-f["input_ids"].size(0))), value=self.tokenizer.pad_token_id) for f in batch_data])
        attention_mask = torch.stack([F.pad(f["attention_mask"][:max_length], (0, max(0, max_length-f["attention_mask"].size(0)))) for f in batch_data])
        return_dict = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }
        if "labels" in batch_data[0]:
            labels = torch.stack([F.pad(f["labels"][:max_length], (0, max(0, max_length-f["labels"].size(0))), value=IGNORE_TOKEN_ID) for f in batch_data]) 
            return_dict["labels"] = labels
        return_dict['dataset'] = [f['dataset'] for f in batch_data]
        return return_dict
