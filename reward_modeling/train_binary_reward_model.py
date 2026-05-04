import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
import matplotlib.pyplot as plt
import os
from sklearn.metrics import accuracy_score, precision_recall_curve, auc, roc_curve, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
import json
from datetime import datetime

class BinaryRewardDataset(Dataset):
    """
    二分类奖励模型数据集
    """
    def __init__(self, positive_features, negative_features, num_samples=None):
        """
        初始化数据集
        
        参数:
            positive_features: 正例特征
            negative_features: 负例特征
            num_samples: 采样数量，如果为None则使用所有样本
        """
        self.positive_features = torch.FloatTensor(positive_features)
        self.negative_features = torch.FloatTensor(negative_features)
        
        if num_samples is not None and num_samples < len(positive_features) + len(negative_features):
            # 随机采样
            pos_samples = min(num_samples // 2, len(positive_features))
            neg_samples = min(num_samples - pos_samples, len(negative_features))
            
            pos_indices = np.random.choice(len(positive_features), pos_samples, replace=False)
            neg_indices = np.random.choice(len(negative_features), neg_samples, replace=False)
            
            self.positive_features = self.positive_features[pos_indices]
            self.negative_features = self.negative_features[neg_indices]
        
        # 合并特征和标签
        self.features = torch.cat([self.positive_features, self.negative_features], dim=0)
        self.labels = torch.cat([
            torch.ones(len(self.positive_features)),
            torch.zeros(len(self.negative_features))
        ], dim=0)
        
        # 打乱数据
        indices = torch.randperm(len(self.features))
        self.features = self.features[indices]
        self.labels = self.labels[indices]
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

class RewardModel(nn.Module):
    """
    二分类奖励模型
    """
    def __init__(self, input_dim, hidden_dim=256, dropout_rate=0.2):
        super(RewardModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.model(x).squeeze()

def find_boundary_samples(features, negative_features, index, k, m):
    """
    找到边界样本
    
    参数:
        features: 特征矩阵
        negative_features: 负例特征矩阵
        index: 近邻索引
        k: 近邻数量
        m: 每个样本选择的边界样本数量
    
    返回:
        边界样本列表
    """
    boundary_samples = []
    
    # 对每个正例样本，找到k个最近的负例
    for i in range(len(features)):
        # 查询k个最近邻
        distances, indices = index.kneighbors(features[i:i+1], n_neighbors=k)
        
        # 获取对应的负例
        neighbors = negative_features[indices[0]]
        
        # 随机选择m个边界样本
        if len(neighbors) > m:
            selected_indices = np.random.choice(len(neighbors), m, replace=False)
            selected_neighbors = neighbors[selected_indices]
        else:
            selected_neighbors = neighbors
        
        boundary_samples.append(selected_neighbors)
    
    return np.vstack(boundary_samples)

def synthesize_outliers(boundary_samples, num_outliers, std=0.1):
    """
    合成异常值
    
    参数:
        boundary_samples: 边界样本
        num_outliers: 每个边界样本生成的异常值数量
        std: 高斯噪声的标准差
    
    返回:
        合成的异常值
    """
    outliers = []
    
    for sample in boundary_samples:
        # 为每个边界样本生成num_outliers个异常值
        for _ in range(num_outliers):
            # 添加高斯噪声
            noise = np.random.normal(0, std, size=sample.shape)
            outlier = sample + noise
            outliers.append(outlier)
    
    return np.array(outliers)

def accept_outliers(outliers, pos_index, neg_index, k, top_n, lambda_weight=1.0):
    """
    接受异常值
    
    参数:
        outliers: 候选异常值
        pos_index: 正例近邻索引
        neg_index: 负例近邻索引
        k: 近邻数量
        top_n: 选择的异常值数量
        lambda_weight: 权重参数
    
    返回:
        接受的异常值
    """
    scores = []
    
    for i, outlier in enumerate(outliers):
        # 计算到正例和负例的距离
        pos_distances, _ = pos_index.kneighbors(outlier.reshape(1, -1), n_neighbors=k)
        neg_distances, _ = neg_index.kneighbors(outlier.reshape(1, -1), n_neighbors=k)
        
        # 计算平均距离
        avg_pos_dist = np.mean(pos_distances)
        avg_neg_dist = np.mean(neg_distances)
        
        # 计算得分：负例距离 - lambda * 正例距离
        # 我们希望异常值远离负例，但不要太远离正例
        score = avg_neg_dist - lambda_weight * avg_pos_dist
        scores.append((i, score))
    
    # 按得分降序排序
    scores.sort(key=lambda x: x[1], reverse=True)
    
    # 选择得分最高的top_n个异常值
    selected_indices = [scores[i][0] for i in range(min(top_n, len(scores)))]
    
    return outliers[selected_indices]

def generate_outliers_for_training(train_positive, train_negative, k=5000, m=100, 
                                 num_outliers_per_boundary=5, std=0.01, top_n=1000, lambda_weight=1.0):
    """
    为训练生成异常值
    
    参数:
        train_positive: 训练集正例特征
        train_negative: 训练集负例特征
        k: 近邻数量
        m: 每个样本选择的边界样本数量
        num_outliers_per_boundary: 每个边界样本生成的异常值数量
        std: 高斯噪声的标准差
        top_n: 选择的异常值数量
        lambda_weight: 权重参数
    
    返回:
        接受的异常值
    """
    print("开始生成训练异常值...")
    
    # 构建负例的近邻索引
    print("构建负例近邻索引...")
    neg_index = NearestNeighbors(n_neighbors=k, algorithm='auto', n_jobs=-1)
    neg_index.fit(train_negative)
    
    # 找到边界样本
    print(f"为{len(train_positive)}个正例样本找到边界样本...")
    boundary_samples = find_boundary_samples(train_positive, train_negative, neg_index, k, m)
    print(f"找到{len(boundary_samples)}个边界样本")
    
    # 合成异常值
    print(f"为每个边界样本生成{num_outliers_per_boundary}个异常值...")
    outliers = synthesize_outliers(boundary_samples, num_outliers_per_boundary, std)
    print(f"合成了{len(outliers)}个候选异常值")
    
    # 构建正例的近邻索引
    print("构建正例近邻索引...")
    pos_index = NearestNeighbors(n_neighbors=k, algorithm='auto', n_jobs=-1)
    pos_index.fit(train_positive)
    
    # 接受异常值
    print(f"选择{top_n}个最佳异常值...")
    accepted_outliers = accept_outliers(outliers, pos_index, neg_index, k, top_n, lambda_weight)
    print(f"接受了{len(accepted_outliers)}个异常值")
    
    return accepted_outliers

def train_reward_model_with_outliers(train_positive, train_negative, val_positive=None, val_negative=None, 
                                   batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2, 
                                   early_stopping_patience=5, output_dir="binary_reward_model_results", num_samples=None,
                                   outlier_params=None, use_early_stopping=True, use_original_data=False):
    """
    训练带有异常值的二分类奖励模型
    
    参数:
        train_positive: 训练集正例特征
        train_negative: 训练集负例特征
        val_positive: 验证集正例特征，如果为None则从训练集中划分
        val_negative: 验证集负例特征，如果为None则从训练集中划分
        batch_size: 批次大小
        epochs: 训练轮数
        lr: 学习率
        hidden_dim: 隐藏层维度
        dropout_rate: Dropout比率
        early_stopping_patience: 早停耐心值
        output_dir: 输出目录
        num_samples: 采样数量，如果为None则使用所有样本
        outlier_params: 异常值参数，如果为None则不使用异常值
        use_early_stopping: 是否使用早停
        use_original_data: 是否使用原始数据（与异常值一起）
    
    返回:
        训练好的模型和训练历史
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 如果没有提供验证集，则从训练集中划分
    if val_positive is None or val_negative is None:
        print("从训练集中划分验证集...")
        # 划分比例为80%训练，20%验证
        train_size = int(0.8 * len(train_positive))
        val_size = int(0.8 * len(train_negative))
        
        val_positive = train_positive[train_size:]
        val_negative = train_negative[val_size:]
        
        train_positive = train_positive[:train_size]
        train_negative = train_negative[:val_size]
    
    print(f"训练集: {len(train_positive)}个正例, {len(train_negative)}个负例")
    print(f"验证集: {len(val_positive)}个正例, {len(val_negative)}个负例")
    
    # 生成异常值
    if outlier_params is not None:
        print("使用异常值进行训练...")
        outliers = generate_outliers_for_training(
            train_positive, 
            train_negative,
            k=outlier_params.get('k', 5000),
            m=outlier_params.get('m', 100),
            num_outliers_per_boundary=outlier_params.get('num_outliers_per_boundary', 5),
            std=outlier_params.get('std', 0.01),
            top_n=outlier_params.get('top_n', 1000),
            lambda_weight=outlier_params.get('lambda_weight', 1.0)
        )
        
        # 将异常值添加到训练集中
        if use_original_data:
            # 使用原始数据和异常值
            train_data = BinaryRewardDataset(
                np.vstack([train_positive, outliers]), 
                train_negative,
                num_samples=num_samples
            )
        else:
            # 只使用异常值作为正例
            train_data = BinaryRewardDataset(
                outliers, 
                train_negative,
                num_samples=num_samples
            )
    else:
        # 不使用异常值
        train_data = BinaryRewardDataset(
            train_positive, 
            train_negative,
            num_samples=num_samples
        )
    
    # 创建验证集
    val_data = BinaryRewardDataset(val_positive, val_negative)
    
    # 创建数据加载器
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    
    # 创建模型
    input_dim = train_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate)
    
    # 定义损失函数和优化器
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练历史
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_auroc': []
    }
    
    # 早停变量
    best_val_loss = float('inf')
    best_val_acc = 0
    best_val_auroc = 0
    patience_counter = 0
    best_model_state = None
    
    # 训练循环
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        train_preds = []
        train_targets = []
        
        for features, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            # 前向传播
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 记录损失和预测
            train_loss += loss.item() * features.size(0)
            train_preds.extend(outputs.detach().cpu().numpy() >= 0.5)
            train_targets.extend(labels.cpu().numpy())
        
        # 计算平均损失和准确率
        train_loss /= len(train_data)
        train_accuracy = accuracy_score(train_targets, train_preds)
        
        # 验证阶段
        model.eval()
        val_loss = 0
        val_preds_raw = []
        val_targets = []
        
        with torch.no_grad():
            for features, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                # 前向传播
                outputs = model(features)
                loss = criterion(outputs, labels)
                
                # 记录损失和预测
                val_loss += loss.item() * features.size(0)
                val_preds_raw.extend(outputs.cpu().numpy())
                val_targets.extend(labels.cpu().numpy())
        
        # 计算平均损失和准确率
        val_loss /= len(val_data)
        val_preds = np.array(val_preds_raw) >= 0.5
        val_accuracy = accuracy_score(val_targets, val_preds)
        
        # 计算AUROC
        val_auroc = roc_auc_score(val_targets, val_preds_raw)
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_accuracy'].append(train_accuracy)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        history['val_auroc'].append(val_auroc)
        
        # 打印进度
        print(f"Epoch {epoch+1}/{epochs}, "
              f"Train Loss: {train_loss:.4f}, "
              f"Train Accuracy: {train_accuracy:.4f}, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val Accuracy: {val_accuracy:.4f}, "
              f"Val AUROC: {val_auroc:.4f}")
        
        # 早停检查
        if use_early_stopping:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_accuracy
                best_val_auroc = val_auroc
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= early_stopping_patience:
                print(f"早停触发，在第{epoch+1}轮后停止训练")
                print(f"最佳验证损失: {best_val_loss:.4f}")
                print(f"最佳验证准确率: {best_val_acc:.4f}")
                print(f"最佳验证AUROC: {best_val_auroc:.4f}")
                model.load_state_dict(best_model_state)
                break
        else:
            # 如果不使用早停，仍然保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_accuracy
                best_val_auroc = val_auroc
                best_model_state = model.state_dict().copy()
    
    # 如果训练完成后没有触发早停，但我们有最佳模型，则加载它
    if not use_early_stopping or patience_counter < early_stopping_patience:
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            print("加载训练过程中的最佳模型")
    
    # 保存模型
    torch.save(model.state_dict(), os.path.join(output_dir, "reward_model.pt"))
    print(f"模型已保存到 {os.path.join(output_dir, 'reward_model.pt')}")
    
    # 绘制训练历史
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Loss Curves')
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_accuracy'], label='Train Accuracy')
    plt.plot(history['val_accuracy'], label='Val Accuracy')
    plt.plot(history['val_auroc'], label='Val AUROC')
    plt.xlabel('Epoch')
    plt.ylabel('Metric')
    plt.legend()
    plt.title('Metric Curves')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_history.png"))
    plt.close()
    
    # 保存训练历史
    with open(os.path.join(output_dir, "training_history.json"), 'w') as f:
        json.dump(history, f)
    
    # 保存训练配置
    config = {
        'batch_size': batch_size,
        'epochs': epochs,
        'lr': lr,
        'hidden_dim': hidden_dim,
        'dropout_rate': dropout_rate,
        'early_stopping_patience': early_stopping_patience,
        'num_samples': num_samples,
        'outlier_params': outlier_params,
        'use_early_stopping': use_early_stopping,
        'use_original_data': use_original_data,
        'train_positive_size': len(train_positive),
        'train_negative_size': len(train_negative),
        'val_positive_size': len(val_positive),
        'val_negative_size': len(val_negative),
        'best_val_loss': best_val_loss,
        'best_val_accuracy': best_val_acc,
        'best_val_auroc': best_val_auroc,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(os.path.join(output_dir, "training_config.json"), 'w') as f:
        json.dump(config, f, indent=4)
    
    return model, history

def evaluate_reward_model(model, test_positive, test_negative, output_dir="binary_reward_model_results"):
    """
    评估奖励模型
    
    参数:
        model: 训练好的模型
        test_positive: 测试集正例特征
        test_negative: 测试集负例特征
        output_dir: 输出目录
    
    返回:
        评估结果
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建测试集
    test_data = BinaryRewardDataset(test_positive, test_negative)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
    
    # 评估模型
    model.eval()
    test_preds_raw = []
    test_targets = []
    
    with torch.no_grad():
        for features, labels in tqdm(test_loader, desc="Evaluating"):
            # 前向传播
            outputs = model(features)
            
            # 记录预测和标签
            test_preds_raw.extend(outputs.cpu().numpy())
            test_targets.extend(labels.cpu().numpy())
    
    # 计算二分类预测
    test_preds = np.array(test_preds_raw) >= 0.5
    
    # 计算准确率
    accuracy = accuracy_score(test_targets, test_preds)
    
    # 计算ROC曲线和AUC
    fpr, tpr, _ = roc_curve(test_targets, test_preds_raw)
    auroc = auc(fpr, tpr)
    
    # 计算PR曲线和AUC
    precision, recall, _ = precision_recall_curve(test_targets, test_preds_raw)
    auprc = auc(recall, precision)
    
    # 打印结果
    print(f"测试准确率: {accuracy:.4f}")
    print(f"测试AUROC: {auroc:.4f}")
    print(f"测试AUPRC: {auprc:.4f}")
    
    # 绘制ROC曲线
    plt.figure(figsize=(10, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(fpr, tpr, label=f'AUROC = {auroc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    
    plt.subplot(2, 1, 2)
    plt.plot(recall, precision, label=f'AUPRC = {auprc:.4f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "evaluation_curves.png"))
    plt.close()
    
    # 保存评估结果
    results = {
        'accuracy': accuracy,
        'auroc': auroc,
        'auprc': auprc,
        'test_positive_size': len(test_positive),
        'test_negative_size': len(test_negative),
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(os.path.join(output_dir, "evaluation_results.json"), 'w') as f:
        json.dump(results, f, indent=4)
    
    return results

def main():
    # 创建输出目录
    output_dir = "binary_reward_model_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载数据
    print("加载数据...")
    # 这里需要根据实际情况加载数据
    # 例如：
    # train_positive = np.load("data/train_positive.npy")
    # train_negative = np.load("data/train_negative.npy")
    # val_positive = np.load("data/val_positive.npy")
    # val_negative = np.load("data/val_negative.npy")
    # test_positive = np.load("data/test_positive.npy")
    # test_negative = np.load("data/test_negative.npy")
    
    # 异常值参数
    outlier_params = {
        'k': 5000,                      # 近邻数量
        'm': 100,                       # 每个样本选择的边界样本数量
        'num_outliers_per_boundary': 5, # 每个边界样本生成的异常值数量
        'std': 0.01,                    # 高斯噪声的标准差
        'top_n': 1000,                  # 选择的异常值数量
        'lambda_weight': 1.0            # 权重参数
    }
    
    # 训练模型
    model, history = train_reward_model_with_outliers(
        train_positive=train_positive,
        train_negative=train_negative,
        val_positive=val_positive,
        val_negative=val_negative,
        batch_size=64,
        epochs=50,
        lr=1e-4,
        hidden_dim=256,
        dropout_rate=0.2,
        early_stopping_patience=5,
        output_dir=output_dir,
        outlier_params=outlier_params,
        use_early_stopping=True,
        use_original_data=True
    )
    
    # 评估模型
    evaluate_reward_model(
        model=model,
        test_positive=test_positive,
        test_negative=test_negative,
        output_dir=output_dir
    )

if __name__ == "__main__":
    main() 