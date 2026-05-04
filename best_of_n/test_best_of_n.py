import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
os.environ['CUDA_VISIBLE_DEVICES'] = "2,3,4,5,6"
import numpy as np
import torch
import torch.nn as nn
import json
from tqdm import tqdm
import argparse
from train.train_bt_reward_model import RewardModel, evaluate_best_of_n

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='加载保存的奖励模型并进行best_of_n测试')
    parser.add_argument('--model_path', type=str, required=True,
                        help='保存的模型权重文件路径')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录')
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 加载多响应测试特征
    multi_response_features_file = '/nobackup2/taoleitian/rm/embeddings/base/qwen_base_test/multi_response/math_code_embeddings.npy'
    multi_response_scores_file = '/nobackup2/taoleitian/rm/embeddings/base/qwen_base_test/multi_response/math_code_scores.npy'
    
    multi_response_features = np.load(multi_response_features_file)
    multi_response_scores = np.load(multi_response_scores_file)
    
    print(f"多响应测试特征形状: {multi_response_features.shape}")
    print(f"多响应测试分数形状: {multi_response_scores.shape}")
    
    # 获取最后一层特征
    if len(multi_response_features.shape) == 4:
        # 形状为 [n_samples, n_responses, n_layers, dim]
        n_samples, n_responses, n_layers, feature_dim = multi_response_features.shape
        # 使用最后一层特征
        multi_response_features_last_layer = multi_response_features[:, :, -1, :]
        print(f"使用最后一层特征，形状: {multi_response_features_last_layer.shape}")
    else:
        # 形状为 [n_samples, n_responses, dim]
        multi_response_features_last_layer = multi_response_features
    
    # 创建模型并加载权重
    input_dim = multi_response_features_last_layer.shape[-1]
    model = RewardModel(input_dim=input_dim, hidden_dim=256, dropout_rate=0.0, num_layers=1)
    model.load_state_dict(torch.load(args.model_path))
    model.to(device)
    model.eval()
    
    # 进行Best-of-N评估
    print("\n进行Best-of-N评估...")
    best_of_n_results = evaluate_best_of_n(model, multi_response_features_last_layer, scores=multi_response_scores, output_dir=args.output_dir)
    
    # 打印结果
    print("\n评估结果:")
    print(f"Top1准确率: {best_of_n_results['top1_accuracy']['accuracy']:.4f}")
    print(f"Baseline - 始终选择第一个回答的正确率: {best_of_n_results['baseline_first_answer']['accuracy']:.4f}")
    print(f"Baseline - Major Vote正确率: {best_of_n_results['baseline_major_vote']['accuracy']:.4f}")
    print(f"Expected Calibration Error (ECE): {best_of_n_results['calibration']['ece']:.4f}")

if __name__ == "__main__":
    main() 