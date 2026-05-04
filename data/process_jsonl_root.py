import json
import sys

def extract_answer(text, prompt):
    # 从prompt长度开始截断
    return text[len(prompt):]

def process_jsonl(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            data = json.loads(line.strip())
            prompt = data["prompt"]
            # 只保留chosen和rejected字段，并提取answer部分
            processed_data = {
                "prompt": prompt,
                "chosen": extract_answer(data["chosen"], prompt),
                "rejected": extract_answer(data["rejected"], prompt)
            }
            f_out.write(json.dumps(processed_data, ensure_ascii=False) + '\n')

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python process_jsonl.py input.jsonl output.jsonl")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    process_jsonl(input_file, output_file) 