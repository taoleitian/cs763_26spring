import json
import itertools
import random
from typing import List, Dict, Any, Tuple

def process_jsonl_to_pairwise(
    input_file: str,
    output_file: str,
    max_pairs_per_sample: int = 5,
    max_samples: int = None,
    include_original_dataset: str = None,
    min_reward_gap: float = 0.0,
    top_n_by_gap: int = None,
    random_selection: bool = False
) -> None:
    """
    处理JSONL文件，为每个样本创建偏好对比数据集。
    
    参数:
        input_file: 输入的JSONL文件路径
        output_file: 输出的JSONL文件路径
        max_pairs_per_sample: 每个样本选择reward gap最大的前k个对比对
        max_samples: 最多处理的基础样本数量
        include_original_dataset: 原始数据集路径，如果提供则将其样本添加到结果中
        min_reward_gap: 最小reward gap阈值，只选择gap大于此值的对比对
        top_n_by_gap: 如果提供，则按reward gap排序后只选择前N个样本
        random_selection: 是否随机选择对比对，如果为True则随机选择，否则选择reward gap最大的
    """
    # 读取输入文件
    samples = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    
    # 如果设置了max_samples限制，则只处理指定数量的样本
    if max_samples is not None:
        samples = samples[:max_samples]
    
    # 创建偏好对比数据集
    pairwise_data = []
    
    # 处理原有样本
    for sample in samples:
        prompt = sample.get("prompt", "")
        answers = sample.get("answers", [])
        rewards = sample.get("model_rewards", [])
        
        # 创建(答案, 奖励)对并按奖励排序
        answer_reward_pairs = list(zip(answers, rewards))
        
        # 生成所有可能的对比对
        all_pairs = list(itertools.combinations(answer_reward_pairs, 2))
        
        if random_selection:
            # 完全随机选择对比对，不考虑reward gap
            selected_pairs = random.sample(all_pairs, min(max_pairs_per_sample, len(all_pairs)))
            top_pairs = []
            for pair in selected_pairs:
                # 随机决定哪个作为chosen，哪个作为rejected
                if random.random() < 0.5:
                    chosen = pair[0][0]
                    chosen_reward = pair[0][1]
                    rejected = pair[1][0]
                    rejected_reward = pair[1][1]
                else:
                    chosen = pair[1][0]
                    chosen_reward = pair[1][1]
                    rejected = pair[0][0]
                    rejected_reward = pair[0][1]
                
                top_pairs.append({
                    "chosen": chosen,
                    "chosen_reward": chosen_reward,
                    "rejected": rejected,
                    "rejected_reward": rejected_reward,
                    "reward_gap": chosen_reward - rejected_reward
                })
        else:
            # 计算每个对的reward gap并保存
            pairs_with_gap = []
            for pair in all_pairs:
                # 确保reward更高的作为chosen，更低的作为rejected
                if pair[0][1] > pair[1][1]:
                    chosen = pair[0][0]
                    chosen_reward = pair[0][1]
                    rejected = pair[1][0]
                    rejected_reward = pair[1][1]
                else:
                    chosen = pair[1][0]
                    chosen_reward = pair[1][1]
                    rejected = pair[0][0]
                    rejected_reward = pair[0][1]
                
                # 计算reward gap
                reward_gap = chosen_reward - rejected_reward
                
                # 只考虑gap大于阈值的样本
                if reward_gap >= min_reward_gap:
                    pairs_with_gap.append({
                        "chosen": chosen,
                        "chosen_reward": chosen_reward,
                        "rejected": rejected,
                        "rejected_reward": rejected_reward,
                        "reward_gap": reward_gap
                    })
            
            # 按reward gap从大到小排序
            pairs_with_gap.sort(key=lambda x: x['reward_gap'], reverse=True)
            # 选择reward gap最大的前k个对比对
            top_pairs = pairs_with_gap[:max_pairs_per_sample]
        
        # 为每个选定的对比对创建数据条目
        for pair in top_pairs:
            # 创建偏好对比条目
            pairwise_item = {
                "prompt": prompt,
                "chosen": pair["chosen"],
                #"chosen_reward": pair["chosen_reward"],
                "rejected": pair["rejected"],
                #"rejected_reward": pair["rejected_reward"],
                "reward_gap": pair["reward_gap"]
            }
            
            pairwise_data.append(pairwise_item)
    
    # 如果提供了top_n_by_gap参数，按reward gap排序后只保留前N个样本
    if top_n_by_gap is not None and top_n_by_gap > 0:
        pairwise_data.sort(key=lambda x: x['reward_gap'], reverse=True)
        pairwise_data = pairwise_data[:top_n_by_gap]
        print(f"基于reward gap选择了前 {len(pairwise_data)} 个样本，最小gap值为: {pairwise_data[-1]['reward_gap'] if pairwise_data else 'N/A'}")
    
    # 如果提供了原始数据集路径，添加原始数据集样本
    original_samples_count = 0
    if include_original_dataset:
        try:
            with open(include_original_dataset, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        original_item = json.loads(line)
                        pairwise_data.append(original_item)
                        original_samples_count += 1
            print(f"从原始数据集 {include_original_dataset} 添加了 {original_samples_count} 个样本")
        except Exception as e:
            print(f"添加原始数据集时出错: {e}")
    
    # 写入输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in pairwise_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"处理完成！共处理了 {len(samples)} 个基础样本，生成了 {len(pairwise_data) - original_samples_count} 个偏好对比对。")
    if original_samples_count > 0:
        print(f"总共输出了 {len(pairwise_data)} 个样本（包含 {original_samples_count} 个原始数据集样本）")

# 使用示例
if __name__ == "__main__":
    input_file = "/u/l/e/leitiantao/public/npos/test_file/llama_response/llama_8_response_gold_skywork.jsonl"     # 输入文件路径
    #input_file = "/u/l/e/leitiantao/public/npos/test_file/llama_response/llama_8_response_standard_rm.jsonl"     # 输入文件路径
    output_file = "/u/l/e/leitiantao/public/npos/test_file/llama_response/pairwise_8_gold.jsonl"  # 输出文件路径
    max_pairs_per_sample = 7       # 每个样本选择reward gap最大的前3个对比对
    max_samples = 1000             # 最多处理1000个基础样本
    include_original_dataset = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/hh_rlhf/1k/train.jsonl"  # 原始数据集路径
    min_reward_gap = 0.0           # 最小reward gap阈值
    top_n_by_gap = 100000            # 基于reward gap选择前5000个样本
    random_selection = False        # 是否随机选择对比对
    
    process_jsonl_to_pairwise(
        input_file,
        output_file,
        max_pairs_per_sample,
        max_samples,
        include_original_dataset,
        min_reward_gap,
        top_n_by_gap,
        random_selection
    )