import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
os.environ['CUDA_VISIBLE_DEVICES'] = "1,2,3,4"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_curve, auc, roc_curve, roc_auc_score
from tqdm import tqdm
import argparse
import datetime
import random

def set_seed(seed=1000):
    """
    设置随机种子以确保实验可重复性
    
    参数:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"随机种子设置为 {seed} 以确保实验可重复性")

class MLPDataset(Dataset):
    """
    用于MLP模型的数据集
    """
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

class MLPModel(nn.Module):
    """
    MLP模型，用于预测置信度
    """
    def __init__(self, input_dim, hidden_dim=256, dropout_rate=0.0):
        super(MLPModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # 输出置信度，范围在[0,1]之间
        )
    
    def forward(self, x):
        return self.model(x).squeeze()

def train_mlp(train_features, train_labels, val_features=None, val_labels=None,
               batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.0,
               early_stopping_patience=5, output_dir="mlp_results"):
    """
    训练MLP模型
    
    参数:
        train_features: 训练集特征
        train_labels: 训练集标签
        val_features: 验证集特征
        val_labels: 验证集标签
        batch_size: 批次大小
        epochs: 训练轮数
        lr: 学习率
        hidden_dim: 隐藏层维度
        dropout_rate: Dropout比率
        early_stopping_patience: 早停耐心值
        output_dir: 输出目录
    
    返回:
        训练好的模型
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 准备训练数据
    if val_features is None or val_labels is None:
        # 从训练集中划分验证集
        val_ratio = 0.1
        val_size = int(len(train_features) * val_ratio)
        
        val_features = train_features[-val_size:]
        val_labels = train_labels[-val_size:]
        
        train_features = train_features[:-val_size]
        train_labels = train_labels[:-val_size]
    
    # 创建数据集和数据加载器
    train_dataset = MLPDataset(train_features, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = MLPDataset(val_features, val_labels)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # 创建模型
    input_dim = train_features.shape[1]
    model = MLPModel(input_dim, hidden_dim, dropout_rate).to(device)
    
    # 定义损失函数和优化器
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练模型
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    
    print(f"开始训练，共{epochs}个epoch，每个epoch约{len(train_loader)}个batch")
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(inputs)
            
            # 计算损失
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                inputs, labels = inputs.to(device), labels.to(device)
                
                # 前向传播
                outputs = model(inputs)
                
                # 计算损失
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                
                # 计算准确率
                predictions = (outputs > 0.5).float()
                val_correct += torch.sum(predictions == labels).item()
                val_total += inputs.size(0)
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        val_accuracy = val_correct / val_total
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
        
        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), f"{output_dir}/best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # 绘制损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('训练和验证损失曲线')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{output_dir}/loss_curve.png", dpi=300)
    plt.close()
    
    # 加载最佳模型
    model.load_state_dict(torch.load(f"{output_dir}/best_model.pt"))
    
    return model

def evaluate_mlp(model, test_features, test_labels, output_dir="mlp_results"):
    """
    评估MLP模型
    
    参数:
        model: 训练好的模型
        test_features: 测试集特征
        test_labels: 测试集标签
        output_dir: 输出目录
    """
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建测试数据集和数据加载器
    test_dataset = MLPDataset(test_features, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=64)
    
    # 评估模型
    model.eval()
    all_predictions = []
    all_labels = []
    correct_count = 0
    total_count = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="评估模型"):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(inputs)
            predictions = (outputs > 0.5).float()
            
            # 收集预测结果
            all_predictions.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # 计算准确率
            correct_count += torch.sum(predictions == labels).item()
            total_count += inputs.size(0)
    
    accuracy = correct_count / total_count
    
    # 计算ROC曲线和AUC
    fpr, tpr, _ = roc_curve(all_labels, all_predictions)
    roc_auc = roc_auc_score(all_labels, all_predictions)
    
    # 计算PR曲线和AUC
    precision, recall, _ = precision_recall_curve(all_labels, all_predictions)
    pr_auc = auc(recall, precision)
    
    # 绘制ROC曲线
    plt.figure(figsize=(10, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(f"{output_dir}/roc_curve.png", dpi=300)
    plt.close()
    
    # 绘制PR曲线
    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.2f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.savefig(f"{output_dir}/pr_curve.png", dpi=300)
    plt.close()
    
    # 保存评估结果
    results = {
        'accuracy': float(accuracy),
        'roc_auc': float(roc_auc),
        'pr_auc': float(pr_auc),
        'total_samples': int(total_count),
        'correct_predictions': int(correct_count)
    }
    
    with open(f"{output_dir}/evaluation_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n评估结果:")
    print(f"准确率: {accuracy:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    print(f"结果已保存到: {output_dir}")
    
    return results

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练MLP模型')
    parser.add_argument('--train_size', type=float, default=100.0,
                        help='训练样本数量，单位为k (千)。例如：10表示10k个数据，0.1表示100个数据，-1表示使用全部数据。')
    parser.add_argument('--batch_size', type=int, default=512,
                        help='训练批次大小')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='隐藏层维度')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout比率')
    parser.add_argument('--seed', type=int, default=100,
                        help='随机种子，用于确保实验可重复性')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 设置训练样本数量，单位为k (千)
    train_sample_size = args.train_size
    
    # 创建输出目录，包含训练样本数量信息
    if train_sample_size > 0:
        if train_sample_size.is_integer():
            sample_size_str = f"{int(train_sample_size)}k"
        else:
            sample_size_str = f"{train_sample_size}k"
    else:
        sample_size_str = "all"
    
    output_dir = f"mlp_results_{sample_size_str}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存训练配置
    with open(f"{output_dir}/config.txt", "w") as f:
        if train_sample_size > 0:
            if train_sample_size.is_integer():
                f.write(f"训练样本数量: {int(train_sample_size)}k\n")
            else:
                f.write(f"训练样本数量: {train_sample_size}k\n")
        else:
            f.write(f"训练样本数量: 全部\n")
        f.write(f"批次大小: {args.batch_size}\n")
        f.write(f"训练轮数: {args.epochs}\n")
        f.write(f"学习率: {args.lr}\n")
        f.write(f"隐藏层维度: {args.hidden_dim}\n")
        f.write(f"Dropout比率: {args.dropout}\n")
        f.write(f"训练时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 加载特征和标签
    print("加载特征文件...")
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/rm/acemath_7b/train_100k.npy").astype(np.float32)
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/rm/acemath_7b/test.npy").astype(np.float32)
    
    # 从特征中提取标签
    train_labels = (train_features[:, 0, :] > train_features[:, 1, :]).astype(np.float32)
    test_labels = (test_features[:, 0, :] > test_features[:, 1, :]).astype(np.float32)
    
    # 根据train_sample_size选择训练样本数量
    if train_sample_size > 0:
        # 将k转换为实际样本数
        sample_count = int(train_sample_size * 1000)
        # 确保不超过可用样本数
        sample_count = min(sample_count, train_features.shape[0])
        
        # 随机选择样本
        total_samples = train_features.shape[0]
        random_indices = np.random.choice(total_samples, sample_count, replace=False)
        
        train_features = train_features[random_indices]
        train_labels = train_labels[random_indices]
        
        print(f"随机选择{train_sample_size}k个样本进行训练 (实际样本数: {sample_count})")
    else:
        print(f"使用全部训练样本: {train_features.shape[0]}个")
    
    # 训练模型
    print("\n开始训练MLP模型...")
    model = train_mlp(
        train_features, 
        train_labels,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout,
        output_dir=output_dir
    )
    
    # 评估模型
    print("\n评估MLP模型...")
    evaluate_mlp(model, test_features, test_labels, output_dir)

if __name__ == "__main__":
    main() 