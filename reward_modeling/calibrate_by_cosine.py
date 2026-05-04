import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
from typing import List, Dict, Tuple, Optional
from torch.utils.data import Dataset, DataLoader

def cosine_similarity(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """
    计算两个向量之间的余弦相似度
    
    参数:
        x1: 第一个向量，形状为 [n_samples, dim]
        x2: 第二个向量，形状为 [n_samples, dim]
    
    返回:
        余弦相似度，形状为 [n_samples]
    """
    # 确保输入是numpy数组
    x1 = np.array(x1)
    x2 = np.array(x2)
    
    # 计算余弦相似度
    dot_product = np.sum(x1 * x2, axis=1)
    norm1 = np.sqrt(np.sum(x1 * x1, axis=1))
    norm2 = np.sqrt(np.sum(x2 * x2, axis=1))
    
    # 避免除以零
    epsilon = 1e-8
    similarity = dot_product / (norm1 * norm2 + epsilon)
    
    return similarity

class CosineCalibrator:
    """
    基于余弦相似度的校准器
    """
    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
        self.bin_edges = np.linspace(0, 1, n_bins + 1)
        self.bin_stats = []
        
    def fit(self, confidences: np.ndarray, accuracies: np.ndarray, 
            cosine_sims: np.ndarray) -> None:
        """
        拟合校准器
        
        参数:
            confidences: 模型预测的置信度，形状为 [n_samples]
            accuracies: 实际准确率，形状为 [n_samples]
            cosine_sims: 余弦相似度，形状为 [n_samples]
        """
        # 将数据分成bins
        bin_indices = np.digitize(confidences, self.bin_edges) - 1
        
        for bin_idx in range(self.n_bins):
            # 获取当前bin的样本索引
            bin_mask = bin_indices == bin_idx
            if np.sum(bin_mask) == 0:
                continue
                
            # 计算当前bin的统计信息
            bin_conf = float(np.mean(confidences[bin_mask]))
            bin_acc = float(np.mean(accuracies[bin_mask]))
            bin_cosine = float(np.mean(cosine_sims[bin_mask]))
            bin_size = int(np.sum(bin_mask))
            
            # 计算当前bin的校准误差
            bin_error = float(abs(bin_conf - bin_acc))
            bin_weight = float(bin_size / len(confidences))
            
            self.bin_stats.append({
                'bin_idx': int(bin_idx),
                'bin_start': float(self.bin_edges[bin_idx]),
                'bin_end': float(self.bin_edges[bin_idx + 1]),
                'confidence': bin_conf,
                'accuracy': bin_acc,
                'cosine_sim': bin_cosine,
                'size': bin_size,
                'error': bin_error,
                'weight': bin_weight
            })
    
    def calibrate(self, confidences: np.ndarray, cosine_sims: np.ndarray) -> np.ndarray:
        """
        使用余弦相似度校准预测的置信度
        
        参数:
            confidences: 原始置信度，形状为 [n_samples]
            cosine_sims: 余弦相似度，形状为 [n_samples]
        
        返回:
            校准后的置信度，形状为 [n_samples]
        """
        calibrated_confidences = confidences.copy()
        
        # 对每个样本进行校准
        for i in range(len(confidences)):
            conf = confidences[i]
            cosine = cosine_sims[i]
            
            # 找到对应的bin
            bin_idx = np.digitize(conf, self.bin_edges) - 1
            bin_idx = min(bin_idx, self.n_bins - 1)  # 确保不超过最大bin索引
            
            # 获取该bin的统计信息
            bin_stat = next((stat for stat in self.bin_stats if stat['bin_idx'] == bin_idx), None)
            if bin_stat is None:
                continue
                
            # 使用余弦相似度调整置信度
            # 如果余弦相似度高，增加置信度；如果低，降低置信度
            cosine_factor = cosine / bin_stat['cosine_sim']
            calibrated_confidences[i] = conf * cosine_factor
            
            # 确保校准后的置信度在[0,1]范围内
            calibrated_confidences[i] = np.clip(calibrated_confidences[i], 0, 1)
        
        return calibrated_confidences
    
    def get_ece(self) -> float:
        """
        获取Expected Calibration Error (ECE)
        
        返回:
            ECE值
        """
        ece = 0
        for stat in self.bin_stats:
            ece += stat['error'] * stat['weight']
        return float(ece)

class CalibrationDataset(Dataset):
    """
    用于训练校准器的数据集
    """
    def __init__(self, confidences: np.ndarray, cosine_sims: np.ndarray, accuracies: np.ndarray):
        self.confidences = torch.FloatTensor(confidences)
        self.cosine_sims = torch.FloatTensor(cosine_sims)
        self.accuracies = torch.FloatTensor(accuracies)
    
    def __len__(self):
        return len(self.confidences)
    
    def __getitem__(self, idx):
        return self.confidences[idx], self.cosine_sims[idx], self.accuracies[idx]

class MLPCalibrator(nn.Module):
    """
    基于MLP的校准器
    """
    def __init__(self, hidden_dim: int = 64, dropout_rate: float = 0.1):
        super(MLPCalibrator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(2, hidden_dim),  # 输入: [confidence, cosine_sim]
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1),  # 输出: 校准后的置信度
            nn.Sigmoid()  # 确保输出在[0,1]范围内
        )
    
    def forward(self, confidence: torch.Tensor, cosine_sim: torch.Tensor) -> torch.Tensor:
        x = torch.stack([confidence, cosine_sim], dim=1)
        return self.model(x).squeeze()

def train_mlp_calibrator(confidences: np.ndarray, cosine_sims: np.ndarray, 
                        accuracies: np.ndarray, output_dir: str,
                        batch_size: int = 64, epochs: int = 50,
                        lr: float = 1e-4, hidden_dim: int = 64,
                        dropout_rate: float = 0.1) -> MLPCalibrator:
    """
    训练MLP校准器
    
    参数:
        confidences: 原始置信度
        cosine_sims: 余弦相似度
        accuracies: 实际准确率
        output_dir: 输出目录
        batch_size: 批次大小
        epochs: 训练轮数
        lr: 学习率
        hidden_dim: 隐藏层维度
        dropout_rate: Dropout比率
    
    返回:
        训练好的校准器
    """
    # 创建数据集和数据加载器
    dataset = CalibrationDataset(confidences, cosine_sims, accuracies)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 创建模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLPCalibrator(hidden_dim, dropout_rate).to(device)
    
    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # 训练模型
    print("\n训练MLP校准器...")
    train_losses = []
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for conf, cos_sim, acc in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
            conf = conf.to(device)
            cos_sim = cos_sim.to(device)
            acc = acc.to(device)
            
            # 前向传播
            calibrated_conf = model(conf, cos_sim)
            
            # 计算损失
            loss = criterion(calibrated_conf, acc)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        train_losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    
    # 保存训练损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('MLP校准器训练损失')
    plt.grid(True)
    plt.savefig(f'{output_dir}/mlp_training_loss.png')
    plt.close()
    
    return model

def evaluate_calibration(model: nn.Module, test_features: np.ndarray, 
                        scores: np.ndarray, output_dir: str) -> Dict:
    """
    评估模型校准性能
    
    参数:
        model: 训练好的模型
        test_features: 测试集特征，形状为 [n_samples, n_responses, dim]
        scores: 分数数组，形状为 [n_samples, n_responses]
        output_dir: 输出目录
    
    返回:
        评估结果字典
    """
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 获取样本数和每个样本的响应数
    n_samples, n_responses, feature_dim = test_features.shape
    print(f"样本数: {n_samples}, 每个样本的响应数: {n_responses}, 特征维度: {feature_dim}")
    
    # 计算每个样本的每个响应的奖励值
    all_rewards = []
    print("计算所有响应的奖励值...")
    for i in tqdm(range(n_samples)):
        sample_rewards = []
        for j in range(n_responses):
            feature = test_features[i, j]
            reward = model(torch.FloatTensor(feature).unsqueeze(0).to(device)).item()
            sample_rewards.append(reward)
        all_rewards.append(sample_rewards)
    all_rewards = np.array(all_rewards)
    
    # 计算top1预测和置信度
    confidences = []
    accuracies = []
    cosine_sims = []
    correct_count = 0
    
    print("计算预测和校准指标...")
    for i in tqdm(range(n_samples)):
        sample_rewards = all_rewards[i]
        sample_scores = scores[i]
        
        # 找到奖励值最高的响应的索引
        top_idx = np.argmax(sample_rewards)
        
        # 计算预测的置信度（使用softmax）
        rewards_exp = np.exp(sample_rewards)
        confidence = rewards_exp[top_idx] / np.sum(rewards_exp)
        confidences.append(confidence)
        
        # 检查该响应是否为正例
        is_correct = sample_scores[top_idx] == 1
        accuracies.append(1 if is_correct else 0)
        if is_correct:
            correct_count += 1
            
        # 计算余弦相似度
        # 使用top1预测的特征与所有其他响应的特征计算相似度
        top_feature = test_features[i, top_idx]
        other_features = np.delete(test_features[i], top_idx, axis=0)
        similarities = cosine_similarity(
            np.tile(top_feature, (n_responses-1, 1)),
            other_features
        )
        cosine_sim = np.mean(similarities)  # 使用平均相似度
        cosine_sims.append(cosine_sim)
    
    # 转换为numpy数组
    confidences = np.array(confidences)
    accuracies = np.array(accuracies)
    cosine_sims = np.array(cosine_sims)
    
    # 计算原始ECE
    original_ece = 0
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(confidences, bin_edges) - 1
    
    for bin_idx in range(n_bins):
        bin_mask = bin_indices == bin_idx
        if np.sum(bin_mask) == 0:
            continue
        bin_conf = np.mean(confidences[bin_mask])
        bin_acc = np.mean(accuracies[bin_mask])
        bin_size = np.sum(bin_mask)
        bin_error = abs(bin_conf - bin_acc)
        bin_weight = bin_size / len(confidences)
        original_ece += bin_error * bin_weight
    
    # 训练MLP校准器
    mlp_calibrator = train_mlp_calibrator(
        confidences, cosine_sims, accuracies,
        output_dir=output_dir,
        batch_size=64,
        epochs=50,
        lr=1e-4,
        hidden_dim=64,
        dropout_rate=0.1
    )
    
    # 使用MLP校准器进行校准
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlp_calibrator.to(device)
    mlp_calibrator.eval()
    
    calibrated_confidences = []
    with torch.no_grad():
        for conf, cos_sim in zip(confidences, cosine_sims):
            conf_tensor = torch.FloatTensor([conf]).to(device)
            cos_sim_tensor = torch.FloatTensor([cos_sim]).to(device)
            calibrated_conf = mlp_calibrator(conf_tensor, cos_sim_tensor).item()
            calibrated_confidences.append(calibrated_conf)
    
    calibrated_confidences = np.array(calibrated_confidences)
    
    # 计算校准后的ECE
    calibrated_ece = 0
    bin_indices = np.digitize(calibrated_confidences, bin_edges) - 1
    
    for bin_idx in range(n_bins):
        bin_mask = bin_indices == bin_idx
        if np.sum(bin_mask) == 0:
            continue
        bin_conf = np.mean(calibrated_confidences[bin_mask])
        bin_acc = np.mean(accuracies[bin_mask])
        bin_size = np.sum(bin_mask)
        bin_error = abs(bin_conf - bin_acc)
        bin_weight = bin_size / len(calibrated_confidences)
        calibrated_ece += bin_error * bin_weight
    
    # 保存结果
    results = {
        'original_metrics': {
            'accuracy': float(correct_count / n_samples),
            'ece': float(original_ece)
        },
        'calibrated_metrics': {
            'ece': float(calibrated_ece),
            'improvement': float(original_ece - calibrated_ece)
        }
    }
    
    # 保存结果到文件
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存JSON结果
    with open(f'{output_dir}/calibration_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # 绘制校准曲线
    plt.figure(figsize=(10, 6))
    
    # 原始校准曲线
    bin_stats = []
    for bin_idx in range(n_bins):
        bin_mask = bin_indices == bin_idx
        if np.sum(bin_mask) == 0:
            continue
        bin_stats.append({
            'confidence': float(np.mean(confidences[bin_mask])),
            'accuracy': float(np.mean(accuracies[bin_mask]))
        })
    
    plt.plot([stat['confidence'] for stat in bin_stats],
             [stat['accuracy'] for stat in bin_stats],
             'b-', label='原始预测')
    
    # 校准后的曲线
    calibrated_bin_stats = []
    for bin_idx in range(n_bins):
        bin_mask = bin_indices == bin_idx
        if np.sum(bin_mask) == 0:
            continue
        calibrated_bin_stats.append({
            'confidence': float(np.mean(calibrated_confidences[bin_mask])),
            'accuracy': float(np.mean(accuracies[bin_mask]))
        })
    
    plt.plot([stat['confidence'] for stat in calibrated_bin_stats],
             [stat['accuracy'] for stat in calibrated_bin_stats],
             'r--', label='校准后')
    
    # 理想校准线
    plt.plot([0, 1], [0, 1], 'k:', label='理想校准')
    
    plt.xlabel('预测置信度')
    plt.ylabel('实际准确率')
    plt.title('校准曲线')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{output_dir}/calibration_curve.png')
    plt.close()
    
    # 保存MLP校准器
    torch.save(mlp_calibrator.state_dict(), f'{output_dir}/mlp_calibrator.pt')
    
    # 打印结果
    print("\n校准评估结果:")
    print(f"原始准确率: {results['original_metrics']['accuracy']:.4f}")
    print(f"原始ECE: {results['original_metrics']['ece']:.4f}")
    print(f"校准后ECE: {results['calibrated_metrics']['ece']:.4f}")
    print(f"ECE改善: {results['calibrated_metrics']['improvement']:.4f}")
    print(f"结果已保存到: {output_dir}")
    
    return results

def main():
    # 加载特征和分数
    print("加载特征文件...")
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/rm/acemath_7b/test.npy").astype(np.float32)
    multi_response_features = np.load("/nobackup2/taoleitian/rm/embeddings/rm/acemath_7b/multi_response/math_code_embeddings.npy")
    multi_response_scores = np.load("/nobackup2/taoleitian/rm/embeddings/rm/acemath_7b/multi_response/math_code_scores.npy")
    
    # 加载训练好的模型
    print("加载模型...")
    model = torch.load("reward_model_results_1k/best_model.pt")
    
    # 评估校准性能
    output_dir = "calibration_results"
    results = evaluate_calibration(model, multi_response_features, multi_response_scores, output_dir)

if __name__ == "__main__":
    main() 