import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import os
from sklearn.metrics import accuracy_score, precision_recall_curve, auc, roc_curve, roc_auc_score
from tqdm import tqdm

class SimpleMLPClassifier(nn.Module):
    """
    简单的两层MLP分类器
    """
    def __init__(self, input_dim, hidden_dim=256, dropout_rate=0.2):
        super(SimpleMLPClassifier, self).__init__()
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

def train_mlp_classifier(train_positive, train_negative, val_positive=None, val_negative=None, 
                         batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2, 
                         early_stopping_patience=5, output_dir="mlp_results"):
    """
    训练MLP分类器
    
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
    
    返回:
        训练好的模型
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 准备训练数据
    if val_positive is None or val_negative is None:
        # 从训练集中划分验证集
        val_ratio = 0.1
        val_pos_size = int(len(train_positive) * val_ratio)
        val_neg_size = int(len(train_negative) * val_ratio)
        
        val_positive = train_positive[-val_pos_size:]
        val_negative = train_negative[-val_neg_size:]
        
        train_positive = train_positive[:-val_pos_size]
        train_negative = train_negative[:-val_neg_size]
    
    # 合并正负例
    X_train = np.vstack([train_positive, train_negative])
    y_train = np.concatenate([np.ones(len(train_positive)), np.zeros(len(train_negative))])
    
    X_val = np.vstack([val_positive, val_negative])
    y_val = np.concatenate([np.ones(len(val_positive)), np.zeros(len(val_negative))])
    
    # 转换为PyTorch张量
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val)
    
    # 创建数据加载器
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # 创建模型
    input_dim = X_train.shape[1]
    model = SimpleMLPClassifier(input_dim, hidden_dim, dropout_rate).to(device)
    
    # 定义损失函数和优化器
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练模型
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(inputs)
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
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                inputs, labels = inputs.to(device), labels.to(device)
                
                # 前向传播
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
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

def evaluate_mlp_classifier(model, test_positive, test_negative, output_dir="mlp_results"):
    """
    评估MLP分类器
    
    参数:
        model: 训练好的模型
        test_positive: 测试集正例特征
        test_negative: 测试集负例特征
        output_dir: 输出目录
    """
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 准备测试数据
    X_test = np.vstack([test_positive, test_negative])
    y_test = np.concatenate([np.ones(len(test_positive)), np.zeros(len(test_negative))])
    
    # 转换为PyTorch张量
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    
    # 模型评估
    model.eval()
    with torch.no_grad():
        y_pred_proba = model(X_test_tensor).cpu().numpy()
    
    # 计算ROC曲线和AUC
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    # 绘制ROC曲线
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, label=f'MLP分类器 (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假正例率 (FPR)')
    plt.ylabel('真正例率 (TPR)')
    plt.title('MLP分类器的ROC曲线')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(f'{output_dir}/roc_curve.png', dpi=300)
    plt.close()
    
    # 计算最佳阈值下的准确率
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
    best_threshold_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_threshold_idx] if best_threshold_idx < len(thresholds) else 0
    
    y_pred = (y_pred_proba >= best_threshold).astype(int)
    accuracy = accuracy_score(y_test, y_pred)
    
    # 计算正例和负例的准确率
    pos_idx = y_test == 1
    neg_idx = y_test == 0
    
    pos_accuracy = accuracy_score(y_test[pos_idx], y_pred[pos_idx])
    neg_accuracy = accuracy_score(y_test[neg_idx], y_pred[neg_idx])
    
    # 保存结果
    with open(f'{output_dir}/evaluation_results.txt', 'w') as f:
        f.write("MLP分类器评估结果\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"ROC曲线下面积 (AUC): {roc_auc:.4f}\n\n")
        
        f.write("最佳阈值下的准确率:\n")
        f.write(f"  阈值: {best_threshold:.4f}\n")
        f.write(f"  总体准确率: {accuracy:.4f}\n")
        f.write(f"  正例准确率: {pos_accuracy:.4f}\n")
        f.write(f"  负例准确率: {neg_accuracy:.4f}\n")
    
    print(f"MLP分类器评估结果已保存到 '{output_dir}/evaluation_results.txt'")
    
    # 绘制预测分布
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.hist(y_pred_proba[pos_idx], bins=50, alpha=0.7, label='正例')
    plt.hist(y_pred_proba[neg_idx], bins=50, alpha=0.7, label='负例')
    plt.axvline(x=best_threshold, color='r', linestyle='--', label=f'阈值 ({best_threshold:.2f})')
    plt.xlabel('预测概率')
    plt.ylabel('频率')
    plt.title('预测概率分布')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.bar(['总体', '正例', '负例'], [accuracy, pos_accuracy, neg_accuracy])
    plt.ylim([0.5, 1.0])
    plt.ylabel('准确率')
    plt.title('不同类别的准确率')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/prediction_distribution.png', dpi=300)
    plt.close()
    
    return {
        'auc': roc_auc,
        'accuracy': accuracy,
        'pos_accuracy': pos_accuracy,
        'neg_accuracy': neg_accuracy,
        'threshold': best_threshold
    }

def compare_with_knn(mlp_results, test_positive, test_negative, train_positive, train_negative, k=100, output_dir="comparison_results"):
    """
    将MLP分类器与KNN方法进行比较
    
    参数:
        mlp_results: MLP评估结果
        test_positive: 测试集正例特征
        test_negative: 测试集负例特征
        train_positive: 训练集正例特征
        train_negative: 训练集负例特征
        k: KNN的k值
        output_dir: 输出目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 合并测试集特征
    X_test = np.vstack([test_positive, test_negative])
    y_test = np.concatenate([np.ones(len(test_positive)), np.zeros(len(test_negative))])
    
    # 计算到训练集正例的KNN距离
    print(f"计算到训练集正例的{k}个最近邻距离...")
    from evaluate_ranking import compute_knn_distances
    pos_distances, _ = compute_knn_distances(X_test, train_positive, k)
    pos_mean_distances = np.mean(pos_distances, axis=1)
    
    # 计算到训练集负例的KNN距离
    print(f"计算到训练集负例的{k}个最近邻距离...")
    neg_distances, _ = compute_knn_distances(X_test, train_negative, k)
    neg_mean_distances = np.mean(neg_distances, axis=1)
    
    # 使用距离比较作为KNN分类器的分数
    # 如果到正例的距离小于到负例的距离，则预测为正例
    knn_scores = neg_mean_distances - pos_mean_distances
    
    # 计算KNN的ROC曲线和AUC
    fpr, tpr, thresholds = roc_curve(y_test, knn_scores)
    knn_auc = auc(fpr, tpr)
    
    # 计算KNN的最佳阈值下的准确率
    precision, recall, thresholds = precision_recall_curve(y_test, knn_scores)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
    best_threshold_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_threshold_idx] if best_threshold_idx < len(thresholds) else 0
    
    knn_pred = (knn_scores >= best_threshold).astype(int)
    knn_accuracy = accuracy_score(y_test, knn_pred)
    
    # 计算KNN的正例和负例的准确率
    pos_idx = y_test == 1
    neg_idx = y_test == 0
    
    knn_pos_accuracy = accuracy_score(y_test[pos_idx], knn_pred[pos_idx])
    knn_neg_accuracy = accuracy_score(y_test[neg_idx], knn_pred[neg_idx])
    
    # 绘制ROC曲线比较
    plt.figure(figsize=(10, 8))
    
    # MLP的ROC曲线
    mlp_fpr, mlp_tpr, _ = roc_curve(y_test, mlp_results['mlp_scores'])
    plt.plot(mlp_fpr, mlp_tpr, label=f'MLP分类器 (AUC = {mlp_results["auc"]:.4f})')
    
    # KNN的ROC曲线
    plt.plot(fpr, tpr, label=f'KNN方法 (AUC = {knn_auc:.4f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假正例率 (FPR)')
    plt.ylabel('真正例率 (TPR)')
    plt.title('MLP分类器与KNN方法的ROC曲线比较')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(f'{output_dir}/roc_comparison.png', dpi=300)
    plt.close()
    
    # 绘制准确率比较
    plt.figure(figsize=(10, 6))
    
    methods = ['总体准确率', '正例准确率', '负例准确率']
    mlp_accuracies = [mlp_results['accuracy'], mlp_results['pos_accuracy'], mlp_results['neg_accuracy']]
    knn_accuracies = [knn_accuracy, knn_pos_accuracy, knn_neg_accuracy]
    
    x = np.arange(len(methods))
    width = 0.35
    
    plt.bar(x - width/2, mlp_accuracies, width, label='MLP分类器')
    plt.bar(x + width/2, knn_accuracies, width, label='KNN方法')
    
    plt.xlabel('评估指标')
    plt.ylabel('准确率')
    plt.title('MLP分类器与KNN方法的准确率比较')
    plt.xticks(x, methods)
    plt.ylim([0.5, 1.0])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/accuracy_comparison.png', dpi=300)
    plt.close()
    
    # 保存比较结果
    with open(f'{output_dir}/comparison_results.txt', 'w') as f:
        f.write("MLP分类器与KNN方法的比较\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("ROC曲线下面积 (AUC):\n")
        f.write(f"  MLP分类器: {mlp_results['auc']:.4f}\n")
        f.write(f"  KNN方法: {knn_auc:.4f}\n\n")
        
        f.write("准确率比较:\n")
        f.write(f"  总体准确率:\n")
        f.write(f"    MLP分类器: {mlp_results['accuracy']:.4f}\n")
        f.write(f"    KNN方法: {knn_accuracy:.4f}\n\n")
        
        f.write(f"  正例准确率:\n")
        f.write(f"    MLP分类器: {mlp_results['pos_accuracy']:.4f}\n")
        f.write(f"    KNN方法: {knn_pos_accuracy:.4f}\n\n")
        
        f.write(f"  负例准确率:\n")
        f.write(f"    MLP分类器: {mlp_results['neg_accuracy']:.4f}\n")
        f.write(f"    KNN方法: {knn_neg_accuracy:.4f}\n")
    
    print(f"比较结果已保存到 '{output_dir}/comparison_results.txt'")
    
    return {
        'knn_auc': knn_auc,
        'knn_accuracy': knn_accuracy,
        'knn_pos_accuracy': knn_pos_accuracy,
        'knn_neg_accuracy': knn_neg_accuracy
    }

def main():
    # 创建输出目录
    output_dir = "mlp_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载特征
    print("加载特征文件...")
    
    # 测试集特征
    test_positive_features = np.load("/nobackup2/taoleitian/rm/embeddings/test_2k_positive_AceMath.npy")
    test_negative_features = np.load("/nobackup2/taoleitian/rm/embeddings/test_2k_negative_AceMath.npy")
    
    # 训练集特征
    train_positive_features = np.load("/nobackup2/taoleitian/rm/embeddings/train_10k_positive_AceMath.npy")
    train_negative_features = np.load("/nobackup2/taoleitian/rm/embeddings/train_10k_negative_AceMath.npy")
    
    print(f"测试集Positive特征形状: {test_positive_features.shape}")
    print(f"测试集Negative特征形状: {test_negative_features.shape}")
    print(f"训练集Positive特征形状: {train_positive_features.shape}")
    print(f"训练集Negative特征形状: {train_negative_features.shape}")
    
    # 获取最后一层特征
    last_layer_idx = test_positive_features.shape[1] - 1
    
    test_positive_last_layer = test_positive_features[:, last_layer_idx, :]
    test_negative_last_layer = test_negative_features[:, last_layer_idx, :]
    train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
    train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    
    print(f"使用最后一层(第{last_layer_idx}层)特征进行计算")
    
    # 训练MLP分类器
    print("\n开始训练MLP分类器...")
    model = train_mlp_classifier(
        train_positive_last_layer, 
        train_negative_last_layer,
        batch_size=128,
        epochs=100,
        lr=1e-4,
        hidden_dim=512,
        dropout_rate=0.3,
        output_dir=output_dir
    )
    
    # 评估MLP分类器
    print("\n评估MLP分类器...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 获取MLP的预测分数
    X_test = np.vstack([test_positive_last_layer, test_negative_last_layer])
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    
    model.eval()
    with torch.no_grad():
        mlp_scores = model(X_test_tensor).cpu().numpy()
    
    mlp_results = evaluate_mlp_classifier(model, test_positive_last_layer, test_negative_last_layer, output_dir)
    mlp_results['mlp_scores'] = mlp_scores
    
    # 与KNN方法比较
    print("\n将MLP分类器与KNN方法进行比较...")
    knn_results = compare_with_knn(
        mlp_results,
        test_positive_last_layer, 
        test_negative_last_layer, 
        train_positive_last_layer, 
        train_negative_last_layer,
        k=100,
        output_dir=f"{output_dir}/comparison"
    )
    
    # 打印最终结果
    print("\n最终结果:")
    print(f"MLP分类器 AUC: {mlp_results['auc']:.4f}, 准确率: {mlp_results['accuracy']:.4f}")
    print(f"KNN方法 AUC: {knn_results['knn_auc']:.4f}, 准确率: {knn_results['knn_accuracy']:.4f}")
    
    if mlp_results['accuracy'] > knn_results['knn_accuracy']:
        print("MLP分类器的准确率优于KNN方法")
    else:
        print("KNN方法的准确率优于MLP分类器")

if __name__ == "__main__":
    main() 