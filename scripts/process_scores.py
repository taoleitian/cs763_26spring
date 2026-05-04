import json
import jsonlines

def process_jsonl_files(file1_path, file2_path):
    # 创建字典来存储第一个文件的数据
    input_dict = {}
    
    # 读取第一个jsonl文件
    with jsonlines.open(file1_path) as reader:
        for obj in reader:
            input_dict[obj['input']] = {
                'output': obj['output'],
                'reward': obj['reward']
            }
    
    # 读取第二个jsonl文件并匹配
    matches = []
    with jsonlines.open(file2_path) as reader:
        for obj in reader:
            if obj['input'] in input_dict:
                match = {
                    'input': obj['input'],
                    'reward': input_dict[obj['input']]['reward'],
                    'score': obj['score']
                }
                matches.append(match)
    
    # 打印匹配结果
    print(f"总共找到 {len(matches)} 个匹配")
    for match in matches:
        print("\n找到匹配的输入:")
        print(f"Input: {match['input'][:100]}...")  # 只显示前100个字符
        print(f"Reward: {match['reward']}")
        print(f"Score: {match['score']}")

# 处理文件
file1_path = "100_samples.jsonl"
file2_path = "100_samples_test.jsonl"
process_jsonl_files(file1_path, file2_path) 