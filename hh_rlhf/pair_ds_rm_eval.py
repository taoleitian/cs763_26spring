import json

def process_jsonl(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    new_data = []
    for line in lines:
        data = json.loads(line)
        scores = data['score']
        codes = data['code']
        
        # 检查是否同时包含true和false
        if True in scores and False in scores:
            # 获取true和false对应的内容
            chosen = []
            rejected = []
            for i, score in enumerate(scores):
                if score:
                    chosen.append(codes[i])
                else:
                    rejected.append(codes[i])
            
            # 创建新的格式
            new_entry = {
                "prompt": "### System: You are a math expert. Please reason step by step, and check your final answer inside \\boxed{}.\nUser: " + data['question'],
                "chosen": chosen[0] if chosen else "",  # 取第一个true的回答
                "rejected": rejected[0] if rejected else ""  # 取第一个false的回答
            }
            new_data.append(new_entry)
    
    # 写入新文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in new_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

# 使用示例
input_file = "/u/l/e/leitiantao/public/npos/Qwen2.5-Math/evaluation/outputs/Qwen/Qwen2.5-7B-Instruct/math_eval/math/test_qwen25-math-cot_-1_seed0_t1.0_s0_e-1.jsonl"
output_file = "/u/l/e/leitiantao/public/npos/rm_eval/pair_math_qwen25.jsonl"
process_jsonl(input_file, output_file)