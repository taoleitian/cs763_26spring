import numpy as np
import torch
import matplotlib.pyplot as plt
import os
from sklearn.metrics import accuracy_score, roc_auc_score
from scipy.spatial.distance import cosine
import argparse
import json

def compute_mean_embeddings(features):
    """
    计算特征的平均embedding
    
    参数:
        features: 特征矩阵，形状为 [n_samples, dim]
        
    返回:
        mean_embedding: 平均特征向量，形状为 [dim]
    """
    return np.mean(features, axis=0)

def compute_cosine_similarities(test_features, mean_positive, mean_negative):
    """
    计算测试特征与正负例平均embedding的余弦相似度
    
    参数:
        test_features: 测试特征，形状为 [n_samples, n_responses, dim] 或 [n_samples, dim]
        mean_positive: 正例平均embedding，形状为 [dim]
        mean_negative: 负例平均embedding，形状为 [dim]
        
    返回:
        positive_similarities: 与正例平均embedding的相似度
        negative_similarities: 与负例平均embedding的相似度
    """
    # 确保mean_positive和mean_negative是1维的
    mean_positive = np.squeeze(mean_positive)
    mean_negative = np.squeeze(mean_negative)
    
    # 重塑test_features为2D数组 [n_samples * n_responses, dim]
    original_shape = test_features.shape
    if len(original_shape) == 3:
        n_samples, n_responses, dim = original_shape
        test_features_reshaped = test_features.reshape(-1, dim)  # [n_samples * n_responses, dim]
    else:
        test_features_reshaped = test_features
    
    # 计算余弦相似度
    positive_similarities = np.array([1 - cosine(feat, mean_positive) for feat in test_features_reshaped])
    negative_similarities = np.array([1 - cosine(feat, mean_negative) for feat in test_features_reshaped])
    
    # 如果输入是3D的，重塑回原始形状
    if len(original_shape) == 3:
        positive_similarities = positive_similarities.reshape(n_samples, n_responses)
        negative_similarities = negative_similarities.reshape(n_samples, n_responses)
    
    return positive_similarities, negative_similarities

def evaluate_cosine_accuracy(test_positive, test_negative, train_positive, train_negative, output_dir="cosine_results"):
    """
    评估基于余弦相似度的准确率和AUROC
    
    参数:
        test_positive: 测试集正例特征
        test_negative: 测试集负例特征
        train_positive: 训练集正例特征
        train_negative: 训练集负例特征
        output_dir: 输出目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 确保正负例数量相同
    assert len(test_positive) == len(test_negative), "测试集正例和负例数量必须相同"
    
    # 计算训练集正负例的平均embedding
    mean_positive = compute_mean_embeddings(train_positive)
    mean_negative = compute_mean_embeddings(train_negative)
    
    # 计算测试集与平均embedding的余弦相似度
    pos_to_mean_pos_sim, pos_to_mean_neg_sim = compute_cosine_similarities(test_positive, mean_positive, mean_negative)
    neg_to_mean_pos_sim, neg_to_mean_neg_sim = compute_cosine_similarities(test_negative, mean_positive, mean_negative)
    
    # 计算准确率
    # 方法1：基于与正例平均embedding的相似度
    correct_pos = np.sum(pos_to_mean_pos_sim > neg_to_mean_pos_sim)
    accuracy_pos = correct_pos / len(test_positive)
    
    # 计算正例相似度的AUROC
    y_true = np.concatenate([np.ones(len(test_positive)), np.zeros(len(test_positive))])
    y_score_pos = np.concatenate([pos_to_mean_pos_sim, neg_to_mean_pos_sim])
    auroc_pos = roc_auc_score(y_true, y_score_pos)
    
    # 方法2：基于与负例平均embedding的相似度
    correct_neg = np.sum(pos_to_mean_neg_sim < neg_to_mean_neg_sim)
    accuracy_neg = correct_neg / len(test_positive)
    
    # 计算负例相似度的AUROC
    y_score_neg = np.concatenate([pos_to_mean_neg_sim, neg_to_mean_neg_sim])
    auroc_neg = roc_auc_score(y_true, -y_score_neg)  # 注意这里取负，因为分数越小越好
    
    # 方法3：综合两种相似度的差异
    pos_diff = pos_to_mean_pos_sim - neg_to_mean_pos_sim  # 正例应该与正例平均embedding更相似
    neg_diff = neg_to_mean_neg_sim - pos_to_mean_neg_sim  # 负例应该与负例平均embedding更相似
    
    # 尝试不同的权重组合
    weight_combinations = [
        (1.0, 0.0),  # 只使用正例相似度
        (0.0, 1.0),  # 只使用负例相似度
        (0.5, 0.5),  # 平均权重
        (0.7, 0.3),  # 偏向正例
        (0.3, 0.7),  # 偏向负例
    ]
    
    results = {}
    
    # 记录结果
    results['positive_similarity'] = {
        'accuracy': accuracy_pos,
        'auroc': auroc_pos,
        'correct_count': correct_pos,
        'total_count': len(test_positive)
    }
    
    results['negative_similarity'] = {
        'accuracy': accuracy_neg,
        'auroc': auroc_neg,
        'correct_count': correct_neg,
        'total_count': len(test_positive)
    }
    
    # 计算加权组合的准确率和AUROC
    for w_pos, w_neg in weight_combinations:
        if w_pos == 1.0 and w_neg == 0.0:
            continue
        if w_pos == 0.0 and w_neg == 1.0:
            continue
            
        combined_diff = w_pos * pos_diff + w_neg * neg_diff
        correct_combined = np.sum(combined_diff > 0)
        accuracy_combined = correct_combined / len(test_positive)
        
        # 计算组合的AUROC
        y_score_combined = w_pos * y_score_pos + w_neg * (-y_score_neg)
        auroc_combined = roc_auc_score(y_true, y_score_combined)
        
        method_name = f'weighted_{w_pos}_{w_neg}'
        results[method_name] = {
            'accuracy': accuracy_combined,
            'auroc': auroc_combined,
            'correct_count': correct_combined,
            'total_count': len(test_positive)
        }
    
    # 绘制准确率和AUROC对比图
    plt.figure(figsize=(15, 6))
    methods = list(results.keys())
    accuracies = [results[method]['accuracy'] for method in methods]
    aurocs = [results[method]['auroc'] for method in methods]
    
    x = np.arange(len(methods))
    width = 0.35
    
    plt.bar(x - width/2, accuracies, width, label='准确率', align='center')
    plt.bar(x + width/2, aurocs, width, label='AUROC', align='center')
    plt.xticks(x, methods, rotation=45)
    plt.title('不同相似度计算方法的准确率和AUROC对比')
    plt.ylabel('分数')
    plt.ylim([0.5, 1.0])
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/accuracy_auroc_comparison.png', dpi=300)
    
    # 保存准确率和AUROC结果
    with open(f'{output_dir}/accuracy_auroc_results.txt', 'w') as f:
        f.write("基于余弦相似度的准确率和AUROC评估\n")
        f.write("=" * 50 + "\n\n")
        
        for method, result in results.items():
            f.write(f"{method}:\n")
            f.write(f"  准确率: {result['accuracy']:.4f}\n")
            f.write(f"  AUROC: {result['auroc']:.4f}\n")
            f.write(f"  正确数量: {result['correct_count']} / {result['total_count']}\n\n")
    
    print(f"准确率和AUROC评估结果已保存到 '{output_dir}/accuracy_auroc_results.txt'")
    
    return results

def evaluate_best_of_n(test_features, train_positive, train_negative, golden_rewards, output_dir="best_of_n_results"):
    """
    评估基于余弦相似度的best-of-n性能
    
    参数:
        test_features: 测试集特征，形状为 [n_samples, n_responses, 1, dim]
        train_positive: 训练集正例特征
        train_negative: 训练集负例特征
        golden_rewards: 真实的reward值，形状为 [n_samples, n_responses]
        output_dir: 输出目录
    
    返回:
        results: 包含评估指标的字典
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 压缩多余的维度
    test_features = np.squeeze(test_features)  # 从 [n_samples, n_responses, 1, dim] 变为 [n_samples, n_responses, dim]
    
    # 获取样本数和每个样本的响应数
    n_samples, n_responses, feature_dim = test_features.shape
    print(f"样本数: {n_samples}, 每个样本的响应数: {n_responses}, 特征维度: {feature_dim}")
    
    # 计算训练集正负例的平均embedding
    mean_positive = compute_mean_embeddings(train_positive)
    mean_negative = compute_mean_embeddings(train_negative)
    
    # 定义评分方法
    scoring_methods = {
        'positive_similarity': lambda pos_sim, neg_sim: pos_sim,
        'negative_similarity': lambda pos_sim, neg_sim: -neg_sim,
        'weighted_0.5_0.5': lambda pos_sim, neg_sim: 0.5 * pos_sim + 0.5 * (-neg_sim),
        'weighted_0.7_0.3': lambda pos_sim, neg_sim: 0.7 * pos_sim + 0.3 * (-neg_sim),
        'weighted_0.3_0.7': lambda pos_sim, neg_sim: 0.3 * pos_sim + 0.7 * (-neg_sim),
    }
    
    # 存储每种方法的结果
    method_results = {}
    
    # 对每个评分方法进行评估
    for method_name, scoring_func in scoring_methods.items():
        print(f"\n评估方法: {method_name}")
        
        # 计算每个样本的每个响应的相似度分数
        all_scores = []
        selected_golden_rewards = []
        best_of_n_results = []
        
        for i in range(n_samples):
            # 获取该样本的所有响应特征
            sample_features = test_features[i]
            
            # 计算与正负例平均embedding的余弦相似度
            pos_similarities, neg_similarities = compute_cosine_similarities(
                sample_features, mean_positive, mean_negative
            )
            
            # 计算综合分数
            scores = scoring_func(pos_similarities, neg_similarities)
            all_scores.append(scores)
            
            # 找到分数最高的响应的索引
            top_idx = np.argmax(scores)
            
            # 记录被选中回答的golden reward
            selected_golden_reward = golden_rewards[i, top_idx]
            selected_golden_rewards.append(selected_golden_reward)
            
            # 保存该样本的结果
            sample_result = {
                'sample_id': i,
                'scores': scores.tolist(),
                'golden_rewards': golden_rewards[i].tolist(),
                'top_prediction_idx': int(top_idx),
                'selected_golden_reward': float(selected_golden_reward),
                'top_score': float(scores[top_idx])
            }
            best_of_n_results.append(sample_result)
        
        # 计算平均golden reward
        mean_golden_reward = np.mean(selected_golden_rewards)
        
        # 保存该方法的结果
        method_results[method_name] = {
            'mean_golden_reward': float(mean_golden_reward),
            'selected_golden_rewards': selected_golden_rewards,
            'predictions': {
                'scores': all_scores,
                'top_indices': [result['top_prediction_idx'] for result in best_of_n_results]
            }
        }
        
        print(f"方法 {method_name} 的平均golden reward: {mean_golden_reward:.4f}")
    
    # 保存详细结果
    with open(f'{output_dir}/best_of_n_results.txt', 'w') as f:
        f.write("基于余弦相似度的Best-of-N评估\n")
        f.write("=" * 50 + "\n\n")
        for method_name, result in method_results.items():
            f.write(f"{method_name}:\n")
            f.write(f"  平均golden reward: {result['mean_golden_reward']:.4f}\n")
            f.write(f"  样本数量: {len(result['selected_golden_rewards'])}\n\n")
    
    # 保存预测值和真值
    predictions_data = {
        'method_results': method_results,
        'best_of_n_results': best_of_n_results
    }
    
    np.savez(f'{output_dir}/best_of_n_predictions.npz', **predictions_data)
    
    # 保存详细的best-of-n结果
    with open(f'{output_dir}/best_of_n_detailed_results.json', 'w') as f:
        json.dump({
            'method_results': method_results,
            'best_of_n_results': best_of_n_results,
            'sample_count': n_samples
        }, f, indent=2)
    
    print(f"Best-of-N的预测值和真值已保存到 '{output_dir}/best_of_n_predictions.npz'")
    print(f"详细的Best-of-N结果已保存到 '{output_dir}/best_of_n_detailed_results.json'")
    
    return method_results

def main():
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='评估基于余弦相似度的best-of-n性能')
    parser.add_argument('--test_features', type=str, default="/nobackup2/taoleitian/rm/embeddings/hh_rlhf/qwen_rm_100k/multi_response/multi_response_embeddings.npy",
                        help='测试特征文件路径，形状为 [n_samples, n_responses, dim]')
    parser.add_argument('--train_features', type=str, default="/nobackup2/taoleitian/rm/embeddings/hh_rlhf/qwen_rm_100k/train.npy",
                        help='训练特征文件路径')
    parser.add_argument('--golden_rewards', type=str, default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/qwen_rm_100k/multi_response/multi_response_rewards.npy',
                        help='golden rewards文件路径，形状为 [n_samples, n_responses]')
    parser.add_argument('--output_dir', type=str, default='best_of_n_results',
                        help='结果输出目录')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 保存实验配置
    with open(f'{args.output_dir}/experiment_config.txt', 'w') as f:
        f.write("余弦相似度Best-of-N评估配置\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"测试特征文件: {args.test_features}\n")
        f.write(f"训练特征文件: {args.train_features}\n")
        f.write(f"Golden rewards文件: {args.golden_rewards}\n")
    
    # 加载特征文件
    print("加载特征文件...")
    test_features = np.load(args.test_features)
    train_features = np.load(args.train_features)
    golden_rewards = np.load(args.golden_rewards)
    
    print(f"测试特征形状: {test_features.shape}")
    print(f"训练特征形状: {train_features.shape}")
    print(f"Golden rewards形状: {golden_rewards.shape}")
    
    # 从训练特征中提取正例和负例
    train_positive_features = train_features[:, 0]  # 正例
    train_negative_features = train_features[:, 1]  # 负例
    
    print(f"训练集正例特征形状: {train_positive_features.shape}")
    print(f"训练集负例特征形状: {train_negative_features.shape}")
    
    # 评估best-of-n
    results = evaluate_best_of_n(
        test_features,
        train_positive_features,
        train_negative_features,
        golden_rewards,
        args.output_dir
    )
    
    # 打印每个方法的最佳结果
    best_method = max(results.items(), key=lambda x: x[1]['mean_golden_reward'])[0]
    best_reward = results[best_method]['mean_golden_reward']
    print(f"\n最佳方法: {best_method}")
    print(f"最佳平均golden reward: {best_reward:.4f}")

if __name__ == "__main__":
    main() 