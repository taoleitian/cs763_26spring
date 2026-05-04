#!/usr/bin/env python
"""
运行synthetic_mlp_percent_eval.py脚本，使用5个不同的种子，
并计算三种策略（原始模型、合成模型和组合模型）的平均Best-of-1准确率。
"""

import os
import subprocess
import numpy as np
import re
import argparse
from tqdm import tqdm

def extract_accuracy_from_file(file_path):
    """从结果文件中提取准确率"""
    with open(file_path, 'r') as f:
        content = f.read()
    
    # 提取Best-of-1准确率
    original_pattern = r"Model trained with \d+ known pairs only:.*?Best-of-1 Accuracy: ([\d\.]+)"
    synthetic_pattern = r"Model trained with synthetic data.*?Best-of-1 Accuracy: ([\d\.]+)"
    combined_pattern = r"Model trained with combined data:.*?Best-of-1 Accuracy: ([\d\.]+)"
    
    original_match = re.search(original_pattern, content, re.DOTALL)
    synthetic_match = re.search(synthetic_pattern, content, re.DOTALL)
    combined_match = re.search(combined_pattern, content, re.DOTALL)
    
    results = {}
    
    if original_match:
        results["original"] = float(original_match.group(1))
    
    if synthetic_match:
        results["synthetic"] = float(synthetic_match.group(1))
    
    if combined_match:
        results["combined"] = float(combined_match.group(1))
    
    return results

def run_experiment(seeds, output_base_dir, args_dict, cuda_devices=None):
    """运行实验并收集结果"""
    all_results = []
    
    for seed_idx, seed in enumerate(seeds):
        # 创建当前运行的输出目录
        run_output_dir = os.path.join(output_base_dir, f"run_seed{seed}")
        os.makedirs(run_output_dir, exist_ok=True)
        
        # 构建命令行参数
        cmd_args = ["python", "rm_eval/train/synthetic_mlp_percent_eval.py"]
        cmd_args.append(f"--seed={seed}")
        cmd_args.append(f"--output_dir={run_output_dir}")
        
        # 添加其他参数
        for arg_name, arg_value in args_dict.items():
            if arg_value is not None:
                cmd_args.append(f"--{arg_name}={arg_value}")
        
        # 运行命令
        print(f"\n运行实验 {seed_idx+1}/{len(seeds)}，种子: {seed}")
        
        # 设置环境变量
        env = os.environ.copy()
        if cuda_devices:
            env["CUDA_VISIBLE_DEVICES"] = cuda_devices
        
        subprocess.run(cmd_args, env=env)
        
        # 提取结果
        result_file = os.path.join(run_output_dir, "comparison_results.txt")
        if os.path.exists(result_file):
            results = extract_accuracy_from_file(result_file)
            all_results.append(results)
            print(f"实验 seed={seed} 结果:")
            for k, v in results.items():
                print(f"  {k}: {v:.4f}")
        else:
            print(f"警告: 结果文件 {result_file} 不存在")
    
    return all_results

def calculate_statistics(all_results):
    """计算所有运行的统计数据"""
    if not all_results:
        return {}
    
    # 合并所有结果的键
    all_keys = set()
    for result in all_results:
        all_keys.update(result.keys())
    
    # 计算每个指标的平均值和标准差
    stats = {}
    for key in all_keys:
        values = [result.get(key, float('nan')) for result in all_results]
        values = [v for v in values if not np.isnan(v)]
        if values:
            stats[key] = {
                "mean": np.mean(values),
                "std": np.std(values),
                "values": values
            }
    
    return stats

def main():
    parser = argparse.ArgumentParser(description="运行synthetic_mlp_percent_eval.py多次并计算平均准确率")
    parser.add_argument('--seeds', type=str, default="4,5,6,7,8", help="用逗号分隔的随机种子列表")
    parser.add_argument('--output_dir', type=str, default="synthetic_mlp_multi_runs", help="输出目录")
    parser.add_argument('--n_known_pairs', type=int, default=1000, help="已知样本对数量")
    parser.add_argument('--k', type=int, default=10, help="合成负样本时邻居数量")
    parser.add_argument('--epochs', type=int, default=5, help="训练epoch数")
    parser.add_argument('--train_samples_k', type=int, default=10, help="训练样本数量（千）")
    parser.add_argument('--percentiles', type=str, default=None, help="逗号分隔的百分位列表，例如'0,25,50'")
    parser.add_argument('--cuda_devices', type=str, default=None, help="要使用的CUDA设备，例如'0,1,2'")
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 解析种子列表
    seeds = [int(s) for s in args.seeds.split(',')]
    
    # 准备其他参数
    args_dict = {
        "n_known_pairs": args.n_known_pairs,
        "k": args.k,
        "epochs": args.epochs,
        "train_samples_k": args.train_samples_k,
        "percentiles": args.percentiles
    }
    
    # 运行实验
    all_results = run_experiment(seeds, args.output_dir, args_dict, args.cuda_devices)
    
    # 计算统计数据
    stats = calculate_statistics(all_results)
    
    # 输出结果
    print("\n===== 最终结果 =====")
    print(f"总运行次数: {len(all_results)}")
    
    with open(os.path.join(args.output_dir, "final_results.txt"), "w") as f:
        # 写入实验参数
        f.write("实验参数:\n")
        f.write(f"  种子列表: {args.seeds}\n")
        f.write(f"  已知样本对数量: {args.n_known_pairs}\n")
        f.write(f"  邻居数量: {args.k}\n")
        f.write(f"  训练样本数量: {args.train_samples_k}k\n")
        f.write(f"  百分位: {args.percentiles if args.percentiles else '无'}\n")
        f.write(f"  训练epoch数: {args.epochs}\n")
        f.write(f"  CUDA设备: {args.cuda_devices if args.cuda_devices else '默认'}\n\n")
        
        f.write("Best-of-1准确率:\n")
        print("\nBest-of-1准确率:")
        
        for model_type in ["original", "synthetic", "combined"]:
            if model_type in stats:
                mean = stats[model_type]["mean"]
                std = stats[model_type]["std"]
                print(f"  {model_type}模型: {mean:.4f} ± {std:.4f}")
                f.write(f"  {model_type}模型: {mean:.4f} ± {std:.4f}\n")
                
                # 打印所有运行的值
                values_str = ", ".join([f"{v:.4f}" for v in stats[model_type]["values"]])
                f.write(f"    值: {values_str}\n")
    
    print(f"\n详细结果已保存至 {os.path.join(args.output_dir, 'final_results.txt')}")

if __name__ == "__main__":
    main() 