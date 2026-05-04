import jsonlines
from collections import defaultdict

def process_jsonl_files(file1_path, file2_path):
    # Step 1: 读取第一个 jsonl 文件，归并相同 input 的所有 output
    input_dict = defaultdict(list)

    with jsonlines.open(file1_path) as reader:
        for obj in reader:
            input_dict[obj['input']].append({
                'output': obj['output'],
                'reward': obj['reward']
            })
    
    # Step 2: 读取第二个 jsonl 文件，将其转换为 (input, output) => score 的映射
    score_dict = {}

    with jsonlines.open(file2_path) as reader:
        for obj in reader:
            score_dict[(obj['input'], obj['output'])] = obj['score']
    
    # Step 3: 计算 accuracy
    correct = 0
    total = 0

    for input_text, output_list in input_dict.items():
        # 找到 reward 最高的 output
        best_sample = max(output_list, key=lambda x: x['reward'])
        best_output = best_sample['output']

        # 检查这个 output 在 score_dict 里的得分
        if (input_text, best_output) in score_dict:
            score = score_dict[(input_text, best_output)]
            if score == 1:
                correct += 1
            total += 1

    # 避免除零错误
    accuracy = (correct / total * 100) if total > 0 else 0

    # Step 4: 输出结果
    print(f"总共评估了 {total} 个输入样本")
    print(f"准确率: {accuracy:.2f}%")

# 处理文件
file2_path = "/u/l/e/leitiantao/public/npos/rm_eval/qwen_output.jsonl"
file1_path = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/qwen_math_base_rm/rm.jsonl"
process_jsonl_files(file1_path, file2_path)
