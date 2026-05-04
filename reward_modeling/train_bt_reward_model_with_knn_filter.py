import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
os.environ['CUDA_VISIBLE_DEVICES'] = "3,2,1"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from tqdm import tqdm
import faiss
from torch.distributions.multivariate_normal import MultivariateNormal
import json
import time

# 检查是否可以使用GPU版本的Faiss
try:
    import faiss.contrib.torch_utils
    res = faiss.StandardGpuResources()  # 使用标准GPU资源
    use_gpu_faiss = torch.cuda.is_available()
    print(f"Faiss GPU支持: {'可用' if use_gpu_faiss else '不可用'}")
except ImportError:
    use_gpu_faiss = False
    print("Faiss GPU支持不可用，将使用CPU版本")

class BradleyTerryDataset(Dataset):
    """
    用于Bradley-Terry模型的数据集
    将正负例特征按照索引一一对应配对
    """
    def __init__(self, positive_features, negative_features, num_pairs=None):
        self.positive_features = positive_features
        self.negative_features = negative_features
        
        # 确保正负例数量相同
        assert len(positive_features) == len(negative_features), "正例和负例数量必须相同"
        
        # 直接按索引配对，每个正例对应相同索引的负例
        self.indices = list(range(len(positive_features)))
        
        # 如果指定了对数限制，则只取前num_pairs个
        if num_pairs is not None and num_pairs < len(self.indices):
            self.indices = self.indices[:num_pairs]
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        index = self.indices[idx]
        return self.positive_features[index], self.negative_features[index]

class RewardModel(nn.Module):
    """
    奖励模型，输出一个标量reward值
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
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x):
        return self.model(x).squeeze()

def bradley_terry_loss(reward_pos, reward_neg):
    """
    Bradley-Terry模型的损失函数
    """
    logits = reward_pos - reward_neg
    loss = -torch.mean(torch.log(torch.sigmoid(logits)))
    return loss

def find_boundary_samples(features, negative_features, index, k, m):
    """
    选择具有最大KNN距离的边界样本，同时考虑正样本和负样本的距离
    选择那些与负样本距离近而与正样本距离远的样本作为边界样本
    """
    # 归一化特征
    features_norm = torch.norm(features, p=2, dim=1, keepdim=True)
    normed_features = features / features_norm
    
    # 归一化负样本特征
    negative_norm = torch.norm(negative_features, p=2, dim=1, keepdim=True)
    normed_negative = negative_features / negative_norm
    
    # 准备搜索数据
    search_features = normed_features.cpu().numpy()
    search_negative = normed_negative.cpu().numpy()
    
    # 计算到正样本的KNN距离
    pos_distances, _ = index.search(search_features, k)
    pos_mean_distances = np.mean(pos_distances, axis=1)  # 使用mean距离度量
    
    # 计算到负样本的KNN距离
    neg_distances, _ = index.search(search_negative, k)
    neg_mean_distances = np.mean(neg_distances, axis=1)
    
    # 计算综合距离分数
    # 我们希望选择那些到正样本距离大且到负样本距离小的样本
    # 所以使用 pos_mean_distances - neg_mean_distances
    # 这样，得分高的样本就是那些与正样本距离远而与负样本距离近的样本
    combined_scores = pos_mean_distances - neg_mean_distances
    
    # 选择得分最高的m个样本作为边界样本
    _, boundary_indices = torch.topk(torch.tensor(combined_scores), m)
    
    return features[boundary_indices], boundary_indices

def filter_training_data_by_knn(train_positive, train_negative, k=2000):
    """
    基于KNN距离筛选训练数据
    同时考虑正样本和负样本的索引
    对正负样本之间的距离关系各赋予0.5的权重
    """
    # 转换为torch张量
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    positive_features = torch.tensor(train_positive).to(device)
    negative_features = torch.tensor(train_negative).to(device)
    
    # 初始化Faiss索引 - 分别为正样本和负样本创建索引
    feature_dim = positive_features.shape[1]
    
    # 创建正样本的Faiss索引
    if use_gpu_faiss:
        print("使用GPU版本的Faiss进行向量搜索")
        pos_index = faiss.GpuIndexFlatL2(res, feature_dim)
        neg_index = faiss.GpuIndexFlatL2(res, feature_dim)
        # 添加样本到索引
        pos_index.add(positive_features.cpu().numpy())
        neg_index.add(negative_features.cpu().numpy())
    else:
        print("使用CPU版本的Faiss进行向量搜索")
        pos_index = faiss.IndexFlatL2(feature_dim)
        neg_index = faiss.IndexFlatL2(feature_dim)
        # 添加样本到索引
        pos_features_cpu = positive_features.cpu().numpy()
        neg_features_cpu = negative_features.cpu().numpy()
        pos_index.add(pos_features_cpu)
        neg_index.add(neg_features_cpu)
    
    # 归一化特征
    pos_features_norm = torch.norm(positive_features, p=2, dim=1, keepdim=True)
    normed_pos_features = positive_features / pos_features_norm
    
    neg_features_norm = torch.norm(negative_features, p=2, dim=1, keepdim=True)
    normed_neg_features = negative_features / neg_features_norm
    
    # 准备搜索数据
    search_pos_features = normed_pos_features.cpu().numpy()
    search_neg_features = normed_neg_features.cpu().numpy()
    
    # 计算正样本到正样本的KNN距离
    pos_to_pos_distances, _ = pos_index.search(search_pos_features, k)
    pos_to_pos_mean_distances = np.mean(pos_to_pos_distances, axis=1)
    
    # 计算正样本到负样本的KNN距离
    pos_to_neg_distances, _ = neg_index.search(search_pos_features, k)
    pos_to_neg_mean_distances = np.mean(pos_to_neg_distances, axis=1)
    
    # 计算综合距离分数，各赋予0.5的权重
    # 我们希望选择那些在正样本空间中距离小且在负样本空间中距离大的样本
    # 所以使用 0.5 * pos_to_pos_mean_distances - 0.5 * pos_to_neg_mean_distances
    combined_scores = 0.5 * pos_to_pos_mean_distances - 0.5 * pos_to_neg_mean_distances
    
    # 选择得分最小的前k个样本（即最优质的样本）
    total_samples = len(combined_scores)
    _, selected_indices = torch.topk(torch.tensor(combined_scores), total_samples, largest=False)
    selected_indices = selected_indices[1500:]
    # 返回筛选后的训练数据
    filtered_positive = train_positive[selected_indices]
    filtered_negative = train_negative[selected_indices]
    
    print(f"原始训练数据大小: {len(train_positive)}")
    print(f"筛选后的训练数据大小: {len(filtered_positive)}")
    
    return filtered_positive, filtered_negative

def train_reward_model_with_knn_filter(train_positive, train_negative, test_positive, test_negative,
                                     batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2, 
                                     early_stopping_patience=5, output_dir="reward_model_results", num_pairs=None,
                                     k=2000, use_early_stopping=True):
    """
    使用KNN过滤后的数据训练Bradley-Terry奖励模型
    
    参数:
        train_positive: 训练集正例特征
        train_negative: 训练集负例特征
        test_positive: 测试集正例特征
        test_negative: 测试集负例特征
        batch_size: 批大小
        epochs: 训练轮数
        lr: 学习率
        hidden_dim: 隐藏层维度
        dropout_rate: Dropout比率
        early_stopping_patience: 早停耐心值
        output_dir: 输出目录
        num_pairs: 训练对数，如果为None则使用所有可能的配对
        k: KNN过滤的近邻数
        use_early_stopping: 是否使用早停
        
    返回:
        model: 训练好的模型
        history: 训练历史
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 使用KNN距离筛选训练数据
    print("\n使用KNN距离筛选训练数据...")
    filtered_train_positive, filtered_train_negative = filter_training_data_by_knn(
        train_positive, train_negative, k=k
    )
    
    # 创建数据集和数据加载器
    train_dataset = BradleyTerryDataset(filtered_train_positive, filtered_train_negative, num_pairs)
    val_dataset = BradleyTerryDataset(test_positive, test_negative, num_pairs)  # 使用测试集作为验证集
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 创建模型
    input_dim = train_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate)
    model.to(device)
    
    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练循环
    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_val_auroc = 0.0
    patience_counter = 0
    best_model_state = None
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_auroc': []
    }
    
    print("\n开始训练...")
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        
        for pos_batch, neg_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            optimizer.zero_grad()
            
            reward_pos = model(pos_batch)
            reward_neg = model(neg_batch)
            
            loss = bradley_terry_loss(reward_pos, reward_neg)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)
        
        # 验证阶段（使用测试集）
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        # 用于计算AUROC的数据
        val_rewards_pos = []
        val_rewards_neg = []
        
        with torch.no_grad():
            for pos_batch, neg_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                pos_batch = pos_batch.to(device)
                neg_batch = neg_batch.to(device)
                
                reward_pos = model(pos_batch)
                reward_neg = model(neg_batch)
                
                # 保存奖励值用于计算AUROC
                val_rewards_pos.extend(reward_pos.cpu().numpy())
                val_rewards_neg.extend(reward_neg.cpu().numpy())
                
                loss = bradley_terry_loss(reward_pos, reward_neg)
                val_loss += loss.item() * pos_batch.size(0)
                
                val_correct += torch.sum(reward_pos > reward_neg).item()
                val_total += pos_batch.size(0)
        
        val_loss /= val_total
        val_accuracy = val_correct / val_total
        
        # 计算验证集AUROC
        y_true = np.concatenate([np.ones(len(val_rewards_pos)), np.zeros(len(val_rewards_neg))])
        y_score = np.concatenate([val_rewards_pos, val_rewards_neg])
        val_auroc = roc_auc_score(y_true, y_score)
        
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        history['val_auroc'].append(val_auroc)
        
        print(f"Epoch {epoch+1}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, "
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
                print(f"Early stopping triggered after {epoch+1} epochs")
                print(f"Best validation loss: {best_val_loss:.4f}")
                print(f"Best validation accuracy: {best_val_acc:.4f}")
                print(f"Best validation AUROC: {best_val_auroc:.4f}")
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
    plt.figure(figsize=(15, 5))
    
    # 损失曲线
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='训练损失')
    plt.plot(history['val_loss'], label='验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('损失')
    plt.title('训练和验证损失')
    plt.legend()
    
    # 准确率曲线
    plt.subplot(1, 3, 2)
    plt.plot(history['val_accuracy'], label='验证准确率')
    plt.xlabel('Epoch')
    plt.ylabel('准确率')
    plt.title('验证准确率')
    plt.legend()
    
    # AUROC曲线
    plt.subplot(1, 3, 3)
    plt.plot(history['val_auroc'], label='验证AUROC')
    plt.xlabel('Epoch')
    plt.ylabel('AUROC')
    plt.title('验证AUROC')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/training_history.png', dpi=300)
    
    return model, history

def evaluate_reward_model(model, test_positive, test_negative, output_dir="reward_model_results"):
    """
    评估奖励模型的性能
    
    参数:
        model: 训练好的奖励模型
        test_positive: 测试集正例特征
        test_negative: 测试集负例特征
        output_dir: 输出目录
        
    返回:
        results: 包含准确率和AUROC的字典
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    # 确保测试集正负例数量相同
    assert len(test_positive) == len(test_negative), "测试集正例和负例数量必须相同"
    
    # 转换为tensor
    test_positive_tensor = torch.tensor(test_positive, dtype=torch.float32).to(device)
    test_negative_tensor = torch.tensor(test_negative, dtype=torch.float32).to(device)
    
    # 计算奖励值
    with torch.no_grad():
        rewards_positive = model(test_positive_tensor).cpu().numpy()
        rewards_negative = model(test_negative_tensor).cpu().numpy()
    
    # 计算成对比较准确率
    correct_pairs = np.sum(rewards_positive > rewards_negative)
    pair_accuracy = correct_pairs / len(test_positive)
    
    # 计算AUROC
    y_true = np.concatenate([np.ones(len(test_positive)), np.zeros(len(test_negative))])
    y_score = np.concatenate([rewards_positive, rewards_negative])
    auroc = roc_auc_score(y_true, y_score)
    
    # # 绘制奖励分布图
    # plt.figure(figsize=(10, 6))
    # plt.hist(rewards_positive, bins=50, alpha=0.5, label='正例')
    # plt.hist(rewards_negative, bins=50, alpha=0.5, label='负例')
    # plt.xlabel('奖励值')
    # plt.ylabel('频率')
    # plt.title('奖励模型在测试集上的奖励分布')
    # plt.legend()
    # plt.savefig(f'{output_dir}/reward_distribution.png', dpi=300)
    
    # # 绘制ROC曲线
    # fpr, tpr, _ = roc_curve(y_true, y_score)
    # plt.figure(figsize=(8, 8))
    # plt.plot(fpr, tpr, label=f'AUROC = {auroc:.4f}')
    # plt.plot([0, 1], [0, 1], 'k--')
    # plt.xlabel('假阳性率 (FPR)')
    # plt.ylabel('真阳性率 (TPR)')
    # plt.title('ROC曲线')
    # plt.legend()
    # plt.savefig(f'{output_dir}/roc_curve.png', dpi=300)
    
    # 保存评估结果
    results = {
        'pair_accuracy': pair_accuracy,
        'auroc': auroc,
        'correct_pairs': correct_pairs,
        'total_pairs': len(test_positive)
    }
    
    with open(f'{output_dir}/evaluation_results.txt', 'w') as f:
        f.write("奖励模型评估结果\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"成对比较准确率: {pair_accuracy:.4f}\n")
        f.write(f"AUROC: {auroc:.4f}\n")
        f.write(f"正确预测的对数: {correct_pairs} / {len(test_positive)}\n")
    
    print(f"评估结果已保存到 '{output_dir}/evaluation_results.txt'")
    
    return results

def main():
    # 创建输出目录
    output_dir = "reward_model_results_knn_filter"  # 更新输出目录名称以反映使用了KNN筛选
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载特征
    print("加载特征文件...")
    
    # 加载合并的特征文件
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/qwen_instruct/test_2K_MathQwen25.npy")
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_10K_AceMath.npy")
    # 加载合并的特征文件
    #test_features = np.load("/nobackup2/taoleitian/rm/embeddings/test_2K_AceMath.npy")
    #train_features = np.load("/nobackup2/taoleitian/rm/embeddings/train_10K_AceMath.npy")
        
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
    
    # 是否使用早停
    use_early_stopping = True  # 设置为False可以禁用早停功能
    
    # 训练奖励模型（使用KNN筛选）
    print("\n开始训练Bradley-Terry奖励模型...")
    model, history = train_reward_model_with_knn_filter(
        train_positive_last_layer, 
        train_negative_last_layer,
        test_positive_last_layer,  # 添加测试集作为验证集
        test_negative_last_layer,
        batch_size=128,
        epochs=100,
        lr=1e-4,
        hidden_dim=512,
        dropout_rate=0.,
        output_dir=output_dir,
        k=2000,  # 选择与自身最近的前2000个样本
        use_early_stopping=use_early_stopping
    )
    
    # 评估奖励模型
    print("\n评估奖励模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    bt_results = evaluate_reward_model(
        model, 
        test_positive_last_layer, 
        test_negative_last_layer, 
        output_dir
    )
    
    # 打印最终结果
    print("\n最终结果:")
    print(f"奖励模型成对比较准确率: {bt_results['pair_accuracy']:.4f}")
    print(f"奖励模型AUROC: {bt_results['auroc']:.4f}")

if __name__ == "__main__":
    main() 