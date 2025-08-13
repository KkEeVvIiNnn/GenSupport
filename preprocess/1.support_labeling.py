import re
import os
from openai import OpenAI
import pandas as pd
import argparse
import json
from collections import Counter
from tqdm import tqdm
import random

PROMPT_DICT = {
    "cited": (
        "The \"# Answer\" is the answer of the \"# Question\" according to the \"# References\". Now I need you to do the following: \n"
        "Step1: Find the sentences in the \"# Answer\" which have citation marks following them. It means such sentences contain claims that should be supported by the according reference documents. \n"
        "Step2: For each such sentence, find the according reference documents from the \"# References\". [1] means the first document, [2] means the second document and so on. One sentence may have multiple citation marks. \n"
        "Step3: For each citation mark, find the shortest text span in the according reference document that can best support the claims in this sentence. \n"
        "Step4: Replace these citation marks in the \"# Answer\" with their supporting text spans. Use special tokens <citation> </citation> to wrap each text span. If any sentence has multiple citation marks, keep the original order of the wrapped text spans. \n"
        "Step5: Output the replaced answer. \n"
        "You are only allowed to generate support text spans from the \"# References\" part. Don't generate support text spans from the \"# Answer\" part. \n"
        "You are only allowed to generate support text spans exactly the same as them in the reference documents. Do not do any modification or omit. \n\n"
        "Here are some examples: \n"
        "Example 1: \n"
        "# Question: Which is the most rainy place on the earth? \n"
        "# References: \n"
        "Document [1]: Cherrapunji (with the native name Sohra being more commonly used, and can also be spelled Cherrapunjee or Cherrapunji) is a subdivisional town in the East Khasi Hills district in the Indian state of Meghalaya. It is the traditional capital of aNongkhlaw \"hima\" (Khasi tribal chieftainship constituting a petty state), both known as Sohra or Churra. Cherrapunji has often been credited as being the wettest place on Earth, but for now nearby Mawsynram currently holds that distinction. Cherrapunji still holds the all-time record for the most rainfall in a calendar month for July 1861 and most rain in a year from August 1860 to July 1861. \n"
        "Document [2]: Mawsynram is a village in the East Khasi Hills district of Meghalaya state in north-eastern India, 65 kilometres from Shillong. Mawsynram receives one of the highest rainfalls in India. It is reportedly the wettest place on Earth, with an average annual rainfall of 11,872 mm, but that claim is disputed by Lloró, Colombia, which reported an average yearly rainfall of 12,717 mm between 1952 and 1989 and López de Micay, also in Colombia, which reported an annual 12,892 mm per year between 1960 and 2012. According to the \"Guinness Book of World Records\", Mawsynram received 26,000 mm of rainfall in 1985. \n"
        "Document [3]: Pacific Northwest, and the Sierra Nevada range are the wetter portions of the nation, with average rainfall exceeding per year. The drier areas are the Desert Southwest, Great Basin, valleys of northeast Arizona, eastern Utah, central Wyoming, eastern Oregon and Washington and the northeast of the Olympic Peninsula. The Big Bog on the island of Maui receives, on average, every year, making it the wettest location in the US, and all of Oceania. The annual average rainfall maxima across the continent lie across the northwest from northwest Brazil into northern Peru, Colombia, and Ecuador, then along the Atlantic coast. \n"
        "# Answer: Several places on Earth claim to be the most rainy, such as Lloró, Colombia, which reported an average annual rainfall of 12,717 mm between 1952 and 1989, and López de Micay, Colombia, which reported an annual 12,892 mm between 1960 and 2012 [2]. However, the official record is held by Mawsynram, India with an average annual rainfall of 11,872 mm [2], although nearby town Sohra, India, also known as Cherrapunji, holds the record for most rain in a calendar month for July 1861 and most rain in a year from August 1860 to July 1861 [1]. \n"
        "# Output: Several places on Earth claim to be the most rainy, such as Lloró, Colombia, which reported an average annual rainfall of 12,717 mm between 1952 and 1989, and López de Micay, Colombia, which reported an annual 12,892 mm between 1960 and 2012 <citation> Lloró, Colombia, which reported an average yearly rainfall of 12,717 mm between 1952 and 1989 and López de Micay, also in Colombia, which reported an annual 12,892 mm per year between 1960 and 2012. </citation>. However, the official record is held by Mawsynram, India with an average annual rainfall of 11,872 mm <citation> Mawsynram receives one of the highest rainfalls in India. It is reportedly the wettest place on Earth, with an average annual rainfall of 11,872 mm. According to the \"Guinness Book of World Records\", Mawsynram received 26,000 mm of rainfall in 1985. </citation>, although nearby town Sohra, India, also known as Cherrapunji, holds the record for most rain in a calendar month for July 1861 and most rain in a year from August 1860 to July 1861 <citation> Cherrapunji still holds the all-time record for the most rainfall in a calendar month for July 1861 and most rain in a year from August 1860 to July 1861. </citation>. \n"
        "Example 2: \n"
        "# Question: Why did New York City try to ban food donations to the poor? \n"
        "# References: \n"
        "Document [1]: believe that they are \"helping\" the homeless by passing such laws. In New York City, Mayor Bloomberg has banned citizens from donating food directly to homeless shelters and he is actually convinced that it was the right thing to do for the homeless... Mayor Michael Bloomberg's food police have struck again! Outlawed are food donations to homeless shelters because the city can't assess their salt, fat and fiber content, reports CBS 2's Marcia Kramer. Glenn Richter arrived at a West Side synagogue on Monday to collect surplus bagels - fresh nutritious bagels - to donate to the poor. \n"
        "Document [2]: Amuck: Bloomberg Bans Food Donations in New York City Food Might Be Salty or Too High in Calories, City Explains Washington, D.C. - New York Mayor Michael Bloomberg's administration is now banning all food being offered to the city's homeless shelters. New York City's bureaucrats have become so singularly focused on what people eat, says the National Center for Public Policy Research, that they've lost their common sense. \"So much for serving the homeless: The Bloomberg administration is now taking the term 'food police' to new depths, blocking food donations to all government-run facilities that serve the \n"
        "Document [3]: New York City bans food donations - WND Front Page Health U.S. New York City bans food donations Inability to control 'nutritional content' cited as reason New York City homeless shelters have Mayor Michael Bloomberg to thank for a halt in food donations, for which hungry families are waiting, according to one public policy advocate. \"The Bloomberg administration is now taking the term 'food police' to new depths, blocking food donations to all government-run facilities that serve the city's homeless,\" says Jeff Stier, a National Center for Public Policy Research senior fellow. Currently, no food can be given to government-run, New York City facilities, despite hungry crowds perfectly \n"
        "# Answer: New York City, under Mayor Michael Bloomberg's administration, banned citizens from donating food directly to homeless shelters because the city could not assess the salt, fat, and fiber content [1][2][3]. Bloomberg's administration was heavily criticized for losing their common sense by becoming too focused on what people eat [2]. \n"
        "# Output: New York City, under Mayor Michael Bloomberg's administration, banned citizens from donating food directly to homeless shelters because the city could not assess the salt, fat, and fiber content <citation> Outlawed are food donations to homeless shelters because the city can't assess their salt, fat and fiber content </citation> <citation> Bloomberg Bans Food Donations in New York City Food Might Be Salty or Too High in Calories </citation> <citation> New York City bans food donations Inability to control 'nutritional content' cited as reason </citation>. Bloomberg's administration was heavily criticized for losing their common sense by becoming too focused on what people eat <citation> New York City's bureaucrats have become so singularly focused on what people eat, says the National Center for Public Policy Research, that they've lost their common sense. </citation>. \n\n"
        "Now let's start. \n"
        "# Question: {question}\n"
        "# References: \n{reference}"
        "# Answer: {answer}\n"
        "# Output: "
    ),
    "uncited": (
        "The \"# Answer\" is the answer of the \"# Question\" according to the \"# References\". Now I need you to do the following: \n"
        "Step1: Divide the \"# Answer\" into sentences according to sentence terminators such as periods. \n"
        "Step2: For each sentence, check whether the claims of this sentence should be supported by the documents from the \"# References\" section. \n"
        "Step3: If so, for each such sentence, find the according reference documents. \n"
        "Step4: Then find the shortest text span in the according reference documents that can best support the claims in the sentence. \n"
        "Step5: Append these supporting text spans after these sentences. Use special tokens <citation> </citation> to wrap each text span. If any sentence needs multiple references, you must use multiple such structures. \n"
        "Step5: Output the expanded answer. \n"
        "You are only allowed to generate support text spans from the \"# References\" part. Don't generate support text spans from the \"# Answer\" part. \n"
        "You are only allowed to generate support text spans exactly the same as them in the reference documents. Do not do any modification or omit. \n\n"
        "Here are some examples: \n"
        "Example 1: \n"
        "# Question: Which is the most rainy place on the earth? \n"
        "# References: \n"
        "Document [1]: Cherrapunji (with the native name Sohra being more commonly used, and can also be spelled Cherrapunjee or Cherrapunji) is a subdivisional town in the East Khasi Hills district in the Indian state of Meghalaya. It is the traditional capital of aNongkhlaw \"hima\" (Khasi tribal chieftainship constituting a petty state), both known as Sohra or Churra. Cherrapunji has often been credited as being the wettest place on Earth, but for now nearby Mawsynram currently holds that distinction. Cherrapunji still holds the all-time record for the most rainfall in a calendar month for July 1861 and most rain in a year from August 1860 to July 1861. \n"
        "Document [2]: Mawsynram is a village in the East Khasi Hills district of Meghalaya state in north-eastern India, 65 kilometres from Shillong. Mawsynram receives one of the highest rainfalls in India. It is reportedly the wettest place on Earth, with an average annual rainfall of 11,872 mm, but that claim is disputed by Lloró, Colombia, which reported an average yearly rainfall of 12,717 mm between 1952 and 1989 and López de Micay, also in Colombia, which reported an annual 12,892 mm per year between 1960 and 2012. According to the \"Guinness Book of World Records\", Mawsynram received 26,000 mm of rainfall in 1985. \n"
        "Document [3]: Pacific Northwest, and the Sierra Nevada range are the wetter portions of the nation, with average rainfall exceeding per year. The drier areas are the Desert Southwest, Great Basin, valleys of northeast Arizona, eastern Utah, central Wyoming, eastern Oregon and Washington and the northeast of the Olympic Peninsula. The Big Bog on the island of Maui receives, on average, every year, making it the wettest location in the US, and all of Oceania. The annual average rainfall maxima across the continent lie across the northwest from northwest Brazil into northern Peru, Colombia, and Ecuador, then along the Atlantic coast. \n"
        "# Answer: Several places on Earth claim to be the most rainy, such as Lloró, Colombia, which reported an average annual rainfall of 12,717 mm between 1952 and 1989, and López de Micay, Colombia, which reported an annual 12,892 mm between 1960 and 2012. However, the official record is held by Mawsynram, India with an average annual rainfall of 11,872 mm, although nearby town Sohra, India, also known as Cherrapunji, holds the record for most rain in a calendar month for July 1861 and most rain in a year from August 1860 to July 1861. \n"
        "# Output: Several places on Earth claim to be the most rainy, such as Lloró, Colombia, which reported an average annual rainfall of 12,717 mm between 1952 and 1989, and López de Micay, Colombia, which reported an annual 12,892 mm between 1960 and 2012 <citation> Lloró, Colombia, which reported an average yearly rainfall of 12,717 mm between 1952 and 1989 and López de Micay, also in Colombia, which reported an annual 12,892 mm per year between 1960 and 2012. </citation>. However, the official record is held by Mawsynram, India with an average annual rainfall of 11,872 mm <citation> Mawsynram receives one of the highest rainfalls in India. It is reportedly the wettest place on Earth, with an average annual rainfall of 11,872 mm. According to the \"Guinness Book of World Records\", Mawsynram received 26,000 mm of rainfall in 1985. </citation>, although nearby town Sohra, India, also known as Cherrapunji, holds the record for most rain in a calendar month for July 1861 and most rain in a year from August 1860 to July 1861 <citation> Cherrapunji still holds the all-time record for the most rainfall in a calendar month for July 1861 and most rain in a year from August 1860 to July 1861. </citation>. \n"
        "Example 2: \n"
        "# Question: Why did New York City try to ban food donations to the poor? \n"
        "# References: \n"
        "Document [1]: believe that they are \"helping\" the homeless by passing such laws. In New York City, Mayor Bloomberg has banned citizens from donating food directly to homeless shelters and he is actually convinced that it was the right thing to do for the homeless... Mayor Michael Bloomberg's food police have struck again! Outlawed are food donations to homeless shelters because the city can't assess their salt, fat and fiber content, reports CBS 2's Marcia Kramer. Glenn Richter arrived at a West Side synagogue on Monday to collect surplus bagels - fresh nutritious bagels - to donate to the poor. \n"
        "Document [2]: Amuck: Bloomberg Bans Food Donations in New York City Food Might Be Salty or Too High in Calories, City Explains Washington, D.C. - New York Mayor Michael Bloomberg's administration is now banning all food being offered to the city's homeless shelters. New York City's bureaucrats have become so singularly focused on what people eat, says the National Center for Public Policy Research, that they've lost their common sense. \"So much for serving the homeless: The Bloomberg administration is now taking the term 'food police' to new depths, blocking food donations to all government-run facilities that serve the \n"
        "Document [3]: New York City bans food donations - WND Front Page Health U.S. New York City bans food donations Inability to control 'nutritional content' cited as reason New York City homeless shelters have Mayor Michael Bloomberg to thank for a halt in food donations, for which hungry families are waiting, according to one public policy advocate. \"The Bloomberg administration is now taking the term 'food police' to new depths, blocking food donations to all government-run facilities that serve the city's homeless,\" says Jeff Stier, a National Center for Public Policy Research senior fellow. Currently, no food can be given to government-run, New York City facilities, despite hungry crowds perfectly \n"
        "# Answer: New York City, under Mayor Michael Bloomberg's administration, banned citizens from donating food directly to homeless shelters because the city could not assess the salt, fat, and fiber content. Bloomberg's administration was heavily criticized for losing their common sense by becoming too focused on what people eat. \n"
        "# Output: New York City, under Mayor Michael Bloomberg's administration, banned citizens from donating food directly to homeless shelters because the city could not assess the salt, fat, and fiber content <citation> Outlawed are food donations to homeless shelters because the city can't assess their salt, fat and fiber content </citation> <citation> Bloomberg Bans Food Donations in New York City Food Might Be Salty or Too High in Calories </citation> <citation> New York City bans food donations Inability to control 'nutritional content' cited as reason </citation>. Bloomberg's administration was heavily criticized for losing their common sense by becoming too focused on what people eat <citation> New York City's bureaucrats have become so singularly focused on what people eat, says the National Center for Public Policy Research, that they've lost their common sense. </citation>. \n\n"
        "Now let's start. \n"
        "# Question: {question}\n"
        "# References: \n{reference}"
        "# Answer: {answer}\n"
        "# Output: "
    )
}

REFERENCE_PROMPT = "Document [{no}]: {content} \n"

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


def construct_reference(docs):
    ret = ""
    for no, doc in enumerate(docs):
        ret += REFERENCE_PROMPT.format(no=no+1, content=doc)
    return ret


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_file', type=str)
    parser.add_argument('--model_name', type=str, default="gpt-4o-mini")
    parser.add_argument("--apikey_path", type=str, default="./apikey.txt", help="The path of file that store your openai api key.")
    parser.add_argument("--debug", action="store_true", help="Quickly test a few examples for debug")
    parser.add_argument("--resume", action="store_true", help="Resume from last result file")
    args = parser.parse_args()

    with open(args.apikey_path, encoding="utf8") as f:
        api_key = f.readlines()[0].strip()
    client = OpenAI(api_key=api_key)

    if args.input_file.endswith('json'):
        examples = json.load(open(args.input_file, encoding="utf8"))
    elif args.input_file.endswith('jsonl'):
        examples = load_jsonlines(args.input_file)
    else:
        raise ValueError(f"Unsupported file format: {args.input_file}. Please provide a JSON or JSONL file.")
    output_file = add_prefix_to_filename(args.input_file, f"support{'(debug)' if args.debug else ''}_", new_ext=".jsonl")
    
    if args.debug:
        NUM_DEBUG = 1
        examples = random.sample(examples, k=NUM_DEBUG)
    elif args.resume:
        if os.path.exists(output_file):
            start_idx = 0
            for line in open(output_file, encoding="utf8"):
                start_idx += 1
            examples = examples[start_idx:]
    
    if args.debug or not args.resume:
        output_fd = open(output_file, "w", encoding="utf8")
    else:
        output_fd = open(output_file, "a", encoding="utf8")

    for idx, example in enumerate(tqdm(examples)):
        # if any(dataset in args.input_file for dataset in ['asqa', 'eli5', 'qampari']):
        #     prompt = PROMPT_DICT["uncited"]
        # else:
        #     prompt = PROMPT_DICT["cited"]
        prompt = PROMPT_DICT["cited"]

        question = example["question"]
        if any(dataset in args.input_file for dataset in ['asqa', 'eli5', 'qampari']):
            answer = example["output"][0]
            docs = [doc["text"].strip() for doc in example["docs"]]
        else:
            answer = example["answer"]
            docs = example["references"]
        reference = construct_reference(docs)

        input = prompt.format(question=question, reference=reference, answer=answer)
        try:
            completion = client.chat.completions.create(
                model=args.model_name,
                messages=[{"role": "user", "content": input}],
                # max_tokens=200,
            )
            if args.debug:
                print(input)
                print(completion.choices[0].message.content)
            result = {
                **example,
                "answer_with_support_raw": completion.choices[0].message.content,
            }
        except:
            result = {
                **example,
                "answer_with_support_raw": "ERROR: API error",
            }
        output_fd.write(json.dumps(result, ensure_ascii=False)+'\n')


if __name__ == "__main__":
    main()
