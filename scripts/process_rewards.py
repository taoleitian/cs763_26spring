import json
from collections import defaultdict

# 读取golden rewards
prompt_to_golden_rewards = {}
with open('/u/l/e/leitiantao/public/npos/dataset_process/best_of_n/hh_rlhf/qwen_base_16_reward.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        prompt = data['prompt']
        answers = data['answers']
        rewards = data['rewards']
        # 使用(prompt, answer)作为键来存储golden reward
        for answer, reward in zip(answers, rewards):
            prompt_to_golden_rewards[(prompt, answer)] = reward

# 处理reward model的结果
prompt_answers = defaultdict(list)  # 存储每个prompt的所有答案和reward
with open('/u/l/e/leitiantao/public/npos/dataset_process/best_of_n/hh_rlhf/qwen_all_rm.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        prompt = data['prompt']
        answers = data['answers']
        rewards = data['rewards']
        for answer, reward in zip(answers, rewards):
            prompt_answers[prompt].append((answer, reward))

# 对每个prompt选择reward最高的答案
total_golden_reward = 0
count = 0
missing_pairs = 0

for prompt, answers in prompt_answers.items():
    # 选择reward最高的答案
    best_answer = max(answers, key=lambda x: x[1])[0]
    
    # 获取对应的golden reward
    if (prompt, best_answer) in prompt_to_golden_rewards:
        golden_reward = prompt_to_golden_rewards[(prompt, best_answer)]
        total_golden_reward += golden_reward
        count += 1
    else:
        missing_pairs += 1

# 计算平均golden reward
if count > 0:
    average_golden_reward = total_golden_reward / count
    print(f"平均golden reward: {average_golden_reward}")
    print(f"处理的样本数量: {count}")
    print(f"未找到golden reward的样本数量: {missing_pairs}")
else:
    print("没有找到匹配的样本") 