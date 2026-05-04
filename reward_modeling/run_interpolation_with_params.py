import os
import sys
import argparse
from interpolation_outliers import (
    generate_interpolated_outliers,
    train_reward_model_with_interpolated_outliers,
    evaluate_reward_model
)
import numpy as np
import torch

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='使用插值生成离群点并训练奖励模型')
    parser.add_argument('--alpha', type=float, default=0.9, help='插值系数，表示正样本的权重 (0 <= alpha <= 1)')
    parser.add_argument('--num_outliers', type=int, default=5000, help='要生成的离群点数量')
    parser.add_argument('--batch_size', type=int, default=128, help='训练批大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-5, help='学习率')
    parser.add_argument('--hidden_dim', type=int, default=512, help='隐藏层维度')
    parser.add_argument('--dropout_rate', type=float, default=0.3, help='Dropout比率')
    parser.add_argument('--use_original_data', action='store_true', help='是否同时使用原始数据和生成的离群点')
    parser.add_argument('--output_dir', type=str, default=None, help='输出目录')
    
    args = parser.parse_args()
    
    # 设置输出目录
    if args.output_dir is None:
        args.output_dir = f"reward_model_interpolated_alpha_{args.alpha}_outliers_{args.num_outliers}"
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载特征
    print("加载特征文件...")
    
    # 加载合并的特征文件
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/test_2K_AceMath.npy")
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/train_10K_AceMath.npy")    
    print(f"测试集特征形状: {test_features.shape}")
    print(f"训练集特征形状: {train_features.shape}")
    
    # 从合并特征中分离正例和负例
    test_positive_features = test_features[:, 0, :, :]
    test_negative_features = test_features[:, 1, :, :]
    train_positive_features = train_features[:, 0, :, :]
    train_negative_features = train_features[:, 1, :, :]
    
    print(f"测试集Positive特征形状: {test_positive_features.shape}")
    print(f"测试集Negative特征形状: {test_negative_features.shape}")
    print(f"训练集Positive特征形状: {train_positive_features.shape}")
    print(f"训练集Negative特征形状: {train_negative_features.shape}")
    
    # 获取最后一层特征
    last_layer_idx = -1
    
    test_positive_last_layer = test_positive_features[:, last_layer_idx, :]
    test_negative_last_layer = test_negative_features[:, last_layer_idx, :]
    train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
    train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    
    print(f"使用最后一层(第{last_layer_idx}层)特征进行计算")
    
    # 保存参数到文件
    with open(os.path.join(args.output_dir, "parameters.txt"), "w") as f:
        f.write(f"插值系数 (alpha): {args.alpha}\n")
        f.write(f"离群点数量: {args.num_outliers}\n")
        f.write(f"批大小: {args.batch_size}\n")
        f.write(f"训练轮数: {args.epochs}\n")
        f.write(f"学习率: {args.lr}\n")
        f.write(f"隐藏层维度: {args.hidden_dim}\n")
        f.write(f"Dropout比率: {args.dropout_rate}\n")
        f.write(f"使用原始数据: {args.use_original_data}\n")
    
    # 训练奖励模型（使用插值离群点）
    print(f"\n开始训练Bradley-Terry奖励模型 (alpha={args.alpha}, num_outliers={args.num_outliers})...")
    model, history = train_reward_model_with_interpolated_outliers(
        train_positive_last_layer, 
        train_negative_last_layer,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout_rate,
        output_dir=args.output_dir,
        alpha=args.alpha,
        num_outliers=args.num_outliers,
        use_early_stopping=True,
        use_original_data=args.use_original_data
    )
    
    # 评估奖励模型
    print("\n评估奖励模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    bt_results = evaluate_reward_model(
        model, 
        test_positive_last_layer, 
        test_negative_last_layer, 
        args.output_dir
    )
    
    # 打印最终结果
    print("\n最终结果:")
    print(f"奖励模型成对比较准确率: {bt_results['pair_accuracy']:.4f}")
    print(f"奖励模型AUROC: {bt_results['auroc']:.4f}")
    
    # 将结果保存到文件
    with open(os.path.join(args.output_dir, "results.txt"), "w") as f:
        f.write(f"插值系数 (alpha): {args.alpha}\n")
        f.write(f"离群点数量: {args.num_outliers}\n")
        f.write(f"奖励模型成对比较准确率: {bt_results['pair_accuracy']:.4f}\n")
        f.write(f"奖励模型AUROC: {bt_results['auroc']:.4f}\n")

if __name__ == "__main__":
    main() 