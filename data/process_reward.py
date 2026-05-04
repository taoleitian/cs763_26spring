import json
import os

def read_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def write_jsonl(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

# 读取文件
chosen_path = '/u/l/e/leitiantao/public/npos/dataset_process/ds_path/qwen_base/chosen.jsonl'
rejected_path = '/u/l/e/leitiantao/public/npos/dataset_process/ds_path/qwen_base/rejected.jsonl'
test_path = '/u/l/e/leitiantao/public/npos/dataset_process/ds_path/acemath/math/test.jsonl'

chosen_data = read_jsonl(chosen_path)
rejected_data = read_jsonl(rejected_path)
test_data = read_jsonl(test_path)

print(f"Chosen数据示例:")
print(json.dumps(chosen_data[0], ensure_ascii=False, indent=2))
print("\nRejected数据示例:")
print(json.dumps(rejected_data[0], ensure_ascii=False, indent=2))
print("\nTest数据示例:")
print(json.dumps(test_data[0], ensure_ascii=False, indent=2))

# 创建回答到reward的映射
answer_to_reward = {}

# 处理chosen数据
for item in chosen_data:
    if 'output' in item:
        answer_to_reward[item['output']] = item.get('reward', 1)  # 使用已有的reward或默认为1

# 处理rejected数据
for item in rejected_data:
    if 'output' in item:
        answer_to_reward[item['output']] = item.get('reward', 0)  # 使用已有的reward或默认为0

print(f"找到的unique回答数量: {len(answer_to_reward)}")

# 更新test数据中的reward
for item in test_data:
    if 'chosen' in item:
        reward_chosen = answer_to_reward.get(item['chosen'], None)
        if reward_chosen is not None:
            item['reward'] = reward_chosen
    if 'rejected' in item:
        reward_rejected = answer_to_reward.get(item['rejected'], None)
        if reward_rejected is not None:
            item['reward_rejected'] = reward_rejected

# 保存更新后的test数据
output_path = '/u/l/e/leitiantao/public/npos/dataset_process/ds_path/acemath/math/test_with_reward.jsonl'
write_jsonl(test_data, output_path)

print(f"\n处理完成！结果已保存到: {output_path}")
print(f"总共处理的数据条数: {len(test_data)}")
print(f"成功分配reward的条数: {sum(1 for item in test_data if 'reward' in item)}")
print(f"成功分配rejected reward的条数: {sum(1 for item in test_data if 'reward_rejected' in item)}") 