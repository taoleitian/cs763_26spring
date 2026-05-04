import json

def calculate_average_first_reward(file_path):
    total_reward = 0
    count = 0
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if 'model_rewards' in data and isinstance(data['model_rewards'], list) and len(data['model_rewards']) > 0:
                    total_reward += data['model_rewards'][0]
                    count += 1
                    print(count)
            except json.JSONDecodeError:
                continue
    
    if count == 0:
        return 0
    
    return total_reward / count

if __name__ == "__main__":
    file_path = "/u/l/e/leitiantao/public/npos/test_file/llama_instruct/gold_llama_instruct_skywork.jsonl"
    average_reward = calculate_average_first_reward(file_path)
    print(f"Average of first reward: {average_reward}") 