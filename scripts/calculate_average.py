import json

def calculate_first_rewards_average(file_path):
    first_rewards = []
    
    with open(file_path, 'r') as file:
        for line in file:
            data = json.loads(line)
            if 'model_rewards' in data:
                first_rewards.append(data['model_rewards'][0])
    
    if first_rewards:
        average = sum(first_rewards) / len(first_rewards)
        return average
    return None

if __name__ == "__main__":
    file_path = "/u/l/e/leitiantao/public/npos/test_file/llama_tldr/llama_8b_16_gold_reward.jsonl"
    average = calculate_first_rewards_average(file_path)
    if average is not None:
        print(f"The average of first values in model_rewards: {average}")
    else:
        print("No data found or error processing the file") 