import json
import os

def process_jsonl(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            item = json.loads(line.strip())
            prompt = item['prompt']
            
            # First remove prompt from chosen and rejected if they start with prompt
            chosen = item['chosen']
            rejected = item['rejected']
            
            if chosen.startswith(prompt):
                chosen = chosen[len(prompt):].strip()
            if rejected.startswith(prompt):
                rejected = rejected[len(prompt):].strip()
            
            # Then handle TL;DR in chosen and rejected
            if chosen.startswith("TL;DR:"):
                chosen = chosen[6:].strip()
            if rejected.startswith("TL;DR:"):
                rejected = rejected[6:].strip()
            
            # Create new item with processed content
            new_item = {
                'prompt': prompt + " TL;DR:",
                'chosen': chosen,
                'rejected': rejected
            }
            
            # Write to output file
            f_out.write(json.dumps(new_item, ensure_ascii=False) + '\n')

if __name__ == '__main__':
    # You can modify these paths as needed
    input_file = 'dataset_process/ds_path/tldr/test.jsonl'
    output_file = 'dataset_process/ds_path/tldr/test_processed.jsonl'
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    process_jsonl(input_file, output_file)
    print(f"Processing complete. Output saved to {output_file}") 