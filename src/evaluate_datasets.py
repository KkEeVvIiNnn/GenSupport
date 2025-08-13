import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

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

class EvalDataset(Dataset):
    def __init__(self, args, tokenizer) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.args = args

        self.dataset = json.load(open(f"data/{args.dataset_name}/test.json"))


    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        raw_data = self.dataset[idx]
        input_ids = self.process_data(raw_data)
        ret = {
            "input_ids": input_ids,
            "docs": raw_data["docs"][:5],
            "raw_data": raw_data,
        }
        return ret
        
    def format_doc(self, docs):
        ret = ""
        for idx, doc in enumerate(docs):
            ret += DOC_PROMPT["title"].format(idx=idx+1, title=doc["title"], content=doc["text"])
        return ret

    def process_data(self, data):
        formatted_docs = self.format_doc(data["docs"][:5])

        if self.args.dataset_name in ["ASQA", "ELI5", "NQ-long", "WEBGLM-QA"]:
            instruction = INSTRUCTION["long_form"]
        else:
            instruction = INSTRUCTION["short_form"]

        query = QUESTION_PROMPT.format(instruction=instruction, question=data["question"], docs=formatted_docs)

        input_ids = [self.tokenizer.bos_token_id] + self.tokenizer.encode(query, add_special_tokens=False, verbose=False)
        return input_ids