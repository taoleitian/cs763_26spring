import numpy as np
import torch
import matplotlib.pyplot as plt
import os
from sklearn.metrics import accuracy_score, roc_auc_score
from scipy.spatial.distance import cosine
import argparse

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
        test_features: 测试特征，形状为 [n_samples, dim]
        mean_positive: 正例平均embedding，形状为 [dim]
        mean_negative: 负例平均embedding，形状为 [dim]
        
    返回:
        positive_similarities: 与正例平均embedding的相似度
        negative_similarities: 与负例平均embedding的相似度
    """
    positive_similarities = np.array([1 - cosine(feat, mean_positive) for feat in test_features])
    negative_similarities = np.array([1 - cosine(feat, mean_negative) for feat in test_features])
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

def evaluate_best_of_n(test_features, train_positive, train_negative, n_values=[2, 4, 8, 16, 32], output_dir="best_of_n_results", scores=None):
    """
    评估基于余弦相似度的best-of-n准确率
    
    参数:
        test_features: 测试集特征，形状为 [n_samples, n_candidates, dim, feature_dim]
        train_positive: 训练集正例特征
        train_negative: 训练集负例特征
        n_values: 要评估的n值列表
        output_dir: 输出目录
        scores: 可选的分数数组，形状为 [n_samples, n_candidates]，值为0或1
               如果提供，将用于确定真实标签，而不是假设第一个候选项是正确的
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取最后一层特征
    last_layer_idx = -1
    train_positive_last_layer = train_positive[:, last_layer_idx, :]
    train_negative_last_layer = train_negative[:, last_layer_idx, :]
    
    # 提取测试数据的最后一层特征
    test_last_layer = test_features[:, :, last_layer_idx, :]
    
    print(f"测试特征形状: {test_features.shape}")
    print(f"测试最后一层特征形状: {test_last_layer.shape}")
    
    # 测试样本数量
    n_test_samples = test_last_layer.shape[0]
    # 每个样本的最大候选项数量
    max_candidates = test_last_layer.shape[1]
    
    # 如果提供了分数，打印其形状
    if scores is not None:
        print(f"分数形状: {scores.shape}")
        assert scores.shape[0] == n_test_samples, "分数中的样本数量必须与测试特征匹配"
        assert scores.shape[1] >= max_candidates, "分数中的候选项数量必须至少与测试特征中的一样多"
    else:
        print("未提供分数，假设第一个候选项（索引0）是正确的")
    
    # 确保所有请求的n值都有效
    valid_n_values = [n for n in n_values if n <= max_candidates]
    if len(valid_n_values) < len(n_values):
        print(f"警告：某些n值超过了最大候选项数量({max_candidates})。仅使用有效值: {valid_n_values}")
        n_values = valid_n_values
    
    # 存储每个n值和方法的结果
    best_of_n_results = {}
    
    # 定义评分方法
    scoring_methods = {
        'positive_similarity': lambda pos_sim, neg_sim: pos_sim,
        'negative_similarity': lambda pos_sim, neg_sim: -neg_sim,  # 取负因为较低的相似度更好
        'weighted_0.5_0.5': lambda pos_sim, neg_sim: 0.5 * pos_sim + 0.5 * (-neg_sim),
        'weighted_0.7_0.3': lambda pos_sim, neg_sim: 0.7 * pos_sim + 0.3 * (-neg_sim),
        'weighted_0.3_0.7': lambda pos_sim, neg_sim: 0.3 * pos_sim + 0.7 * (-neg_sim),
    }
    
    # 计算平均embedding
    mean_positive = compute_mean_embeddings(train_positive_last_layer)
    mean_negative = compute_mean_embeddings(train_negative_last_layer)
    
    # 对每个n值进行评估
    for n in n_values:
        print(f"\n评估best-of-{n}...")
        
        # 该n值的结果
        n_results = {}
        
        # 对每个测试样本
        correct_counts = {method: 0 for method in scoring_methods}
        
        # 批量处理所有测试样本的所有候选项
        n_candidates_to_use = min(n, max_candidates)
        all_candidates = test_last_layer[:, :n_candidates_to_use]
        
        print(f"处理{n_test_samples}个样本，每个样本有{n_candidates_to_use}个候选项...")
        
        # 批量计算与正例和负例平均embedding的余弦相似度
        pos_similarities = np.array([1 - cosine(feat, mean_positive) for feat in all_candidates.reshape(-1, all_candidates.shape[-1])])
        neg_similarities = np.array([1 - cosine(feat, mean_negative) for feat in all_candidates.reshape(-1, all_candidates.shape[-1])])
        
        # 重塑回原始形状 [n_samples, n_candidates]
        pos_similarities = pos_similarities.reshape(n_test_samples, n_candidates_to_use)
        neg_similarities = neg_similarities.reshape(n_test_samples, n_candidates_to_use)
        
        # 对每个评分方法计算最佳候选项
        for method_name, scoring_func in scoring_methods.items():
            scores_method = scoring_func(pos_similarities, neg_similarities)
            best_indices = np.argmax(scores_method, axis=1)
            
            # 计算每个样本的置信度（使用softmax）
            confidences = []
            accuracies = []
            
            for i in range(n_test_samples):
                # 计算置信度
                scores_exp = np.exp(scores_method[i])
                confidence = scores_exp[best_indices[i]] / np.sum(scores_exp)
                confidences.append(confidence)
                
                # 检查是否正确
                if scores is not None:
                    is_correct = scores[i, best_indices[i]] == 1
                else:
                    is_correct = best_indices[i] == 0
                accuracies.append(1 if is_correct else 0)
                
                if is_correct:
                    correct_counts[method_name] += 1
            
            # 计算ECE
            n_bins = 10
            bin_edges = np.linspace(0, 1, n_bins + 1)
            bin_indices = np.digitize(confidences, bin_edges) - 1
            
            ece = 0
            bin_stats = []
            
            for bin_idx in range(n_bins):
                bin_mask = bin_indices == bin_idx
                if np.sum(bin_mask) == 0:
                    continue
                    
                bin_conf = float(np.mean(np.array(confidences)[bin_mask]))
                bin_acc = float(np.mean(np.array(accuracies)[bin_mask]))
                bin_size = int(np.sum(bin_mask))
                
                bin_error = float(abs(bin_conf - bin_acc))
                bin_weight = float(bin_size / len(confidences))
                ece += bin_error * bin_weight
                
                bin_stats.append({
                    'bin_idx': int(bin_idx),
                    'bin_start': float(bin_edges[bin_idx]),
                    'bin_end': float(bin_edges[bin_idx + 1]),
                    'confidence': bin_conf,
                    'accuracy': bin_acc,
                    'size': bin_size,
                    'error': bin_error,
                    'weight': bin_weight
                })
            
            # 计算准确率
            accuracy = correct_counts[method_name] / n_test_samples
            
            n_results[method_name] = {
                'accuracy': accuracy,
                'correct_count': correct_counts[method_name],
                'total_count': n_test_samples,
                'calibration': {
                    'ece': float(ece),
                    'bin_stats': bin_stats
                }
            }
            print(f"  {method_name} 的best-of-{n}准确率: {accuracy:.4f}, ECE: {ece:.4f}")
        
        best_of_n_results[n] = n_results
    
    # 绘制每种方法的best-of-n准确率
    plt.figure(figsize=(12, 8))
    
    for method_name in scoring_methods:
        accuracies = [best_of_n_results[n][method_name]['accuracy'] for n in n_values]
        plt.plot(n_values, accuracies, marker='o', label=method_name)
    
    plt.xlabel('n (候选项数量)')
    plt.ylabel('准确率')
    plt.title('Best-of-n准确率对比')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{output_dir}/best_of_n_comparison.png', dpi=300)
    
    # 保存best-of-n结果
    with open(f'{output_dir}/best_of_n_results.txt', 'w') as f:
        f.write("基于余弦相似度的Best-of-n评估\n")
        f.write("=" * 60 + "\n\n")
        
        for n in n_values:
            f.write(f"Best-of-{n}结果:\n")
            for method_name, result in best_of_n_results[n].items():
                f.write(f"  {method_name}:\n")
                f.write(f"    准确率: {result['accuracy']:.4f}\n")
                f.write(f"    正确数量: {result['correct_count']} / {result['total_count']}\n")
                f.write(f"    ECE: {result['calibration']['ece']:.4f}\n")
                f.write("\n")
                f.write("    校准统计信息:\n")
                for stat in result['calibration']['bin_stats']:
                    f.write(f"      区间 [{stat['bin_start']:.2f}, {stat['bin_end']:.2f}]:\n")
                    f.write(f"        样本数量: {stat['size']}\n")
                    f.write(f"        平均置信度: {stat['confidence']:.4f}\n")
                    f.write(f"        实际准确率: {stat['accuracy']:.4f}\n")
                    f.write(f"        校准误差: {stat['error']:.4f}\n")
                    f.write(f"        权重: {stat['weight']:.4f}\n")
                f.write("\n")
            f.write("\n")
    
    print(f"Best-of-n评估结果已保存到'{output_dir}/best_of_n_results.txt'")
    
    return best_of_n_results

def main():
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='评估基于余弦相似度的best-of-n准确率')
    parser.add_argument('--test_features', type=str, default='/nobackup2/taoleitian/rm/embeddings/base_few_shot/qwen_base/multi_response/math_code_embeddings.npy',
                        help='测试特征文件路径，形状为 [n_samples, n_candidates, dim, feature_dim]')
    parser.add_argument('--train_features', type=str, default="/nobackup2/taoleitian/rm/embeddings/base_few_shot/qwen_base/train_10k.npy")
    parser.add_argument('--num_train_samples', type=int, default=10000,
                        help='使用的训练样本数量，默认使用全部样本')
    parser.add_argument('--scores', type=str, default='/nobackup2/taoleitian/rm/embeddings/base_few_shot/qwen_base/multi_response/math_code_scores.npy',
                        help='分数文件路径，形状为 [n_samples, n_candidates]，可选')
    parser.add_argument('--output_dir', type=str, default='best_of_n_results',
                        help='结果输出目录')
    parser.add_argument('--n_values', type=str, default='16',
                        help='best-of-n评估的n值列表，用逗号分隔')
    
    args = parser.parse_args()
    
    # 解析参数
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    n_values = [int(n) for n in args.n_values.split(',')]
    
    # 保存实验配置
    with open(f'{output_dir}/experiment_config.txt', 'w') as f:
        f.write("余弦相似度Best-of-N评估配置\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"测试特征文件: {args.test_features}\n")
        f.write(f"训练特征文件: {args.train_features}\n")
        f.write(f"分数文件: {args.scores if args.scores else '未提供'}\n")
        f.write(f"n值: {n_values}\n")
    
    # 加载特征文件
    print("加载特征文件...")
    
    # 加载特征文件
    test_features = np.load(args.test_features)
    train_features = np.load(args.train_features)
    
    # 如果指定了训练样本数量，则只使用指定数量的样本
    if args.num_train_samples is not None:
        train_features = train_features[:args.num_train_samples]
        print(f"使用{args.num_train_samples}个训练样本")
    
    print(f"测试特征形状: {test_features.shape}")
    print(f"训练特征形状: {train_features.shape}")
    
    # 加载分数文件（如果提供）
    scores = None
    if args.scores:
        print(f"从{args.scores}加载分数...")
        scores = np.load(args.scores)
        print(f"分数形状: {scores.shape}")
    
    # 从训练特征中提取正例和负例
    train_positive_features = train_features[:, 0]  # 正例
    train_negative_features = train_features[:, 1]  # 负例
    
    print(f"训练集正例特征形状: {train_positive_features.shape}")
    print(f"训练集负例特征形状: {train_negative_features.shape}")
    
    # 评估best-of-n
    best_of_n_results = evaluate_best_of_n(
        test_features,
        train_positive_features,
        train_negative_features,
        n_values,
        output_dir,
        scores=scores
    )
    
    # 打印每个n的最佳结果
    for n in n_values:
        best_method = max(best_of_n_results[n].items(), key=lambda x: x[1]['accuracy'])[0]
        best_accuracy = best_of_n_results[n][best_method]['accuracy']
        print(f"Best-of-{n}的最佳方法: {best_method}")
        print(f"Best-of-{n}的最佳准确率: {best_accuracy:.4f}")

if __name__ == "__main__":
    main() 