import json
import tqdm
from transformers import AutoTokenizer

def process_line(line, tokenizer):
    data = json.loads(line)
    prompt = data['prompt']
    chosen = data['rejected']
    
    # 使用tokenizer处理prompt，设置add_special_tokens=False
    tokens = tokenizer.encode(chosen, add_special_tokens=False)
    
    # 创建answers列表，从prompt中减去0到16个token
    answers = []
    for i in range(16):  # 0到16
        if i == 0:
            answers.append(chosen)
        else:
            # 保留除了最后i个token之外的所有token
            truncated_tokens = tokens[:-i]
            # 将tokens转换回文本，设置skip_special_tokens=True
            truncated_text = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
            answers.append(truncated_text)
    
    # 创建新的数据条目
    new_data = {
        'prompt': prompt,
        'answers': answers
    }
    
    return json.dumps(new_data)

def main():
    # 初始化tokenizer
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf", trust_remote_code=True)
    
    input_file = '/u/l/e/leitiantao/public/npos/dataset_process/ds_path/hh_rlhf/100k/test_2k.jsonl'
    output_file = '/u/l/e/leitiantao/public/npos/dataset_process/ds_path/hh_rlhf/multi_token/rejected_16.jsonl'
    
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        for line in tqdm.tqdm(f_in):
            processed_line = process_line(line, tokenizer)
            f_out.write(processed_line + '\n')

if __name__ == '__main__':
    main() 