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
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import seaborn as sns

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


def synthesize_outliers(boundary_samples, num_outliers, std=0.1):
    """
    在边界样本周围合成outliers
    """
    device = boundary_samples.device
    outliers = []
    for sample in boundary_samples:
        # 使用多元高斯分布生成outliers
        mean = sample
        cov = torch.eye(sample.shape[0], device=device) * std
        distribution = MultivariateNormal(mean, cov)
        
        # 为每个边界样本生成多个outliers
        synthetic_outliers = distribution.sample((num_outliers,))
        outliers.append(synthetic_outliers)
    
    return torch.cat(outliers, dim=0)

def accept_outliers(outliers, pos_index, neg_index, k, top_n, lambda_weight=1.0):
    """
    接受得分最高的top_n个outliers:
    得分基于与正样本的距离和与负样本的距离的加权差值
    得分 = lambda_weight * pos_mean_distances - neg_mean_distances
    lambda_weight控制正样本距离的权重
    得分越高表示outlier越远离正样本且越接近负样本
    """
    outliers_norm = torch.norm(outliers, p=2, dim=1, keepdim=True)
    normed_outliers = outliers / outliers_norm
    
    if torch.cuda.is_available() and outliers.is_cuda:
        normed_outliers = normed_outliers.cpu()
    
    # 计算到正样本的KNN距离
    pos_distances, _ = pos_index.search(normed_outliers, k)
    pos_mean_distances = np.mean(pos_distances, axis=1)  # 使用mean距离度量
    
    # 计算到负样本的KNN距离
    neg_distances, _ = neg_index.search(normed_outliers, k)
    neg_mean_distances = np.mean(neg_distances, axis=1)  # 使用mean距离度量
    
    # 计算综合分数：正样本距离乘以lambda_weight再减去负样本距离
    # 分数越高表示outlier越远离正样本且越接近负样本
    combined_scores = lambda_weight * pos_mean_distances - neg_mean_distances
    
    # 选择得分最高的top_n个outliers
    if len(outliers) <= top_n:
        # 如果outliers数量不足top_n，则全部返回
        return outliers
    else:
        # 选择得分最高的top_n个outliers
        top_indices = np.argsort(combined_scores)[-top_n:]
        return outliers[top_indices]

def generate_outliers_for_training(train_positive, train_negative, k=5000, m=100, 
                                 num_outliers_per_boundary=5, std=0.01, top_n=1000, lambda_weight=1.0):
    """
    为训练数据生成outliers
    生成那些与负样本距离近而与正样本距离远的outliers
    每个outlier与生成它的边界样本配对，而不是与负样本配对
    只返回生成的增强数据，不与原始训练数据合并
    lambda_weight控制正样本距离的权重
    对每个边界样本生成的outliers分别选择top_n个，而不是从所有outliers中选择
    """
    # 转换为torch张量
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = torch.tensor(train_positive).to(device)
    negative_samples = torch.tensor(train_negative).to(device)
    
    # 初始化Faiss索引
    feature_dim = features.shape[1]
    
    # 创建Faiss索引，根据是否可用选择GPU或CPU版本
    if use_gpu_faiss:
        print("使用GPU版本的Faiss进行向量搜索")
        pos_index = faiss.GpuIndexFlatL2(res, feature_dim)
        neg_index = faiss.GpuIndexFlatL2(res, feature_dim)
        
        # 添加正样本和负样本到索引
        pos_index.add(features.cpu().numpy())  # GpuIndex可以直接接收numpy数组
        neg_index.add(negative_samples.cpu().numpy())
    else:
        print("使用CPU版本的Faiss进行向量搜索")
        pos_index = faiss.IndexFlatL2(feature_dim)
        neg_index = faiss.IndexFlatL2(feature_dim)
        
        # 添加正样本和负样本到索引
        features_cpu = features.cpu().numpy()
        negative_cpu = negative_samples.cpu().numpy()
        pos_index.add(features_cpu)
        neg_index.add(negative_cpu)
    
    # 找到边界样本（与负样本距离近而与正样本距离远的样本）
    boundary_samples, boundary_indices = find_boundary_samples(
        features, 
        negative_samples,
        neg_index,  # 使用负样本索引
        k, m
    )
    
    # 为每个边界样本分别生成和选择outliers
    all_accepted_outliers = []
    all_corresponding_boundaries = []
    
    print(f"为{len(boundary_samples)}个边界样本分别生成outliers...")
    
    # 对每个边界样本单独处理
    for i, boundary_sample in enumerate(boundary_samples):
        # 为当前边界样本生成outliers
        boundary_sample_expanded = boundary_sample.unsqueeze(0)  # 扩展维度以匹配synthesize_outliers的输入格式
        synthetic_outliers = synthesize_outliers(boundary_sample_expanded, num_outliers_per_boundary, std)
        
        # 计算这些outliers的得分
        outliers_norm = torch.norm(synthetic_outliers, p=2, dim=1, keepdim=True)
        normed_outliers = synthetic_outliers / outliers_norm
        
        # 准备搜索数据
        search_data = normed_outliers.cpu().numpy()
        
        # 计算到正样本的KNN距离
        pos_distances, _ = pos_index.search(search_data, k)
        pos_mean_distances = np.mean(pos_distances, axis=1)  # 使用mean距离度量
        
        # 计算到负样本的KNN距离
        neg_distances, _ = neg_index.search(search_data, k)
        neg_mean_distances = np.mean(neg_distances, axis=1)  # 使用mean距离度量
        
        # 计算综合分数
        combined_scores = lambda_weight * pos_mean_distances - neg_mean_distances
        
        # 选择得分最高的top_n个outliers（如果数量不足top_n，则全部选择）
        top_n_actual = min(top_n, len(synthetic_outliers))
        top_indices = np.argsort(combined_scores)[-top_n_actual:]
        accepted_outliers_for_this_boundary = synthetic_outliers[top_indices]
        
        # 将选中的outliers和对应的边界样本添加到结果中
        for outlier in accepted_outliers_for_this_boundary:
            all_accepted_outliers.append(outlier)
            all_corresponding_boundaries.append(boundary_sample)
    
    # 将结果转换为numpy数组
    augmented_train_positive = []
    augmented_train_negative = []
    
    for boundary, outlier in zip(all_corresponding_boundaries, all_accepted_outliers):
        # outlier作为负样本，原始边界样本作为正样本
        augmented_train_positive.append(boundary.cpu().numpy())
        augmented_train_negative.append(outlier.cpu().numpy())
    
    # 转换为numpy数组
    augmented_train_positive = np.array(augmented_train_positive)
    augmented_train_negative = np.array(augmented_train_negative)
    
    print(f"原始训练数据大小: {len(train_positive)}")
    print(f"生成的outliers数量: {len(augmented_train_positive)}")
    print(f"使用的lambda权重: {lambda_weight}")
    print(f"每个边界样本选择的top outliers数量: {top_n}")
    
    return augmented_train_positive, augmented_train_negative

def train_reward_model_with_outliers(train_positive, train_negative, val_positive=None, val_negative=None, 
                                   batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2, 
                                   early_stopping_patience=5, output_dir="reward_model_results", num_pairs=None,
                                   outlier_params=None, use_early_stopping=True, use_original_data=False):
    """
    使用合成异常点增强的数据训练Bradley-Terry奖励模型
    
    参数:
        train_positive: 训练集正例特征
        train_negative: 训练集负例特征
        val_positive: 验证集正例特征
        val_negative: 验证集负例特征
        batch_size: 批大小
        epochs: 训练轮数
        lr: 学习率
        hidden_dim: 隐藏层维度
        dropout_rate: Dropout比率
        early_stopping_patience: 早停耐心值
        output_dir: 输出目录
        num_pairs: 训练对数，如果为None则使用所有可能的配对
        outlier_params: 异常点生成参数
        use_early_stopping: 是否使用早停
        use_original_data: 是否使用原始数据
        
    返回:
        model: 训练好的模型
        history: 训练历史
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 保存原始训练数据的副本
    original_train_positive = train_positive.copy()
    original_train_negative = train_negative.copy()
    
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
    
    # 生成训练用的outliers
    print("\n生成训练用的outliers...")
    augmented_train_positive, augmented_train_negative = generate_outliers_for_training(
        train_positive, train_negative, **outlier_params
    )
    
    # 根据use_original_data决定是否同时使用原始训练数据和生成的outliers
    if use_original_data:
        # 将生成的outliers与原始训练数据合并
        print(f"同时使用原始训练数据({len(train_positive)}个样本)和生成的outliers({len(augmented_train_positive)}个样本)进行训练")
        combined_train_positive = np.vstack([train_positive, augmented_train_positive])
        combined_train_negative = np.vstack([train_negative, augmented_train_negative])
        
        # 对合并后的数据进行随机打乱
        print("对合并后的数据进行随机打乱...")
        shuffle_indices = np.random.permutation(len(combined_train_positive))
        combined_train_positive = combined_train_positive[shuffle_indices]
        combined_train_negative = combined_train_negative[shuffle_indices]
        
        print(f"合并并打乱后的训练数据大小: {len(combined_train_positive)}")
        
        # 使用合并后的数据进行训练
        train_positive = combined_train_positive
        train_negative = combined_train_negative
    else:
        # 只使用生成的增强数据进行训练
        print(f"仅使用生成的outliers进行训练，数据大小: {len(augmented_train_positive)}")
        train_positive = augmented_train_positive
        train_negative = augmented_train_negative
    
    # 创建数据集和数据加载器
    train_dataset = BradleyTerryDataset(train_positive, train_negative, num_pairs)
    val_dataset = BradleyTerryDataset(val_positive, val_negative, num_pairs)
    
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
        
        # 验证阶段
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
    
    # 绘制奖励分布图
    plt.figure(figsize=(10, 6))
    plt.hist(rewards_positive, bins=50, alpha=0.5, label='正例')
    plt.hist(rewards_negative, bins=50, alpha=0.5, label='负例')
    plt.xlabel('奖励值')
    plt.ylabel('频率')
    plt.title('奖励模型在测试集上的奖励分布')
    plt.legend()
    plt.savefig(f'{output_dir}/reward_distribution.png', dpi=300)
    
    # 绘制ROC曲线
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, label=f'AUROC = {auroc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('假阳性率 (FPR)')
    plt.ylabel('真阳性率 (TPR)')
    plt.title('ROC曲线')
    plt.legend()
    plt.savefig(f'{output_dir}/roc_curve.png', dpi=300)
    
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

def visualize_outliers_and_positives(train_positive, train_negative, augmented_positive, augmented_negative, output_dir="visualization_results"):
    """
    可视化原始正样本和合成的outlier
    
    参数:
        train_positive: 原始训练集正例特征
        train_negative: 原始训练集负例特征
        augmented_positive: 增强数据集的正例特征（边界样本）
        augmented_negative: 增强数据集的负例特征（合成的outlier）
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 将数据转换为numpy数组
    if isinstance(train_positive, torch.Tensor):
        train_positive = train_positive.cpu().numpy()
    if isinstance(train_negative, torch.Tensor):
        train_negative = train_negative.cpu().numpy()
    if isinstance(augmented_positive, torch.Tensor):
        augmented_positive = augmented_positive.cpu().numpy()
    if isinstance(augmented_negative, torch.Tensor):
        augmented_negative = augmented_negative.cpu().numpy()
    
    # 合并所有数据用于降维
    all_data = np.vstack([
        train_positive[:1000],  # 限制数量以加快处理速度
        train_negative[:1000],
        augmented_positive,
        augmented_negative
    ])
    
    # 使用PCA进行初步降维
    print("使用PCA进行初步降维...")
    pca = PCA(n_components=50)
    all_data_pca = pca.fit_transform(all_data)
    
    # 使用t-SNE进行进一步降维到2D
    print("使用t-SNE进行降维到2D...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    all_data_tsne = tsne.fit_transform(all_data_pca)
    
    # 分离降维后的数据
    n_train_pos = min(1000, len(train_positive))
    n_train_neg = min(1000, len(train_negative))
    n_aug_pos = len(augmented_positive)
    
    train_pos_tsne = all_data_tsne[:n_train_pos]
    train_neg_tsne = all_data_tsne[n_train_pos:n_train_pos+n_train_neg]
    aug_pos_tsne = all_data_tsne[n_train_pos+n_train_neg:n_train_pos+n_train_neg+n_aug_pos]
    aug_neg_tsne = all_data_tsne[n_train_pos+n_train_neg+n_aug_pos:]
    
    # 创建可视化
    plt.figure(figsize=(12, 10))
    
    # 绘制原始正样本
    plt.scatter(train_pos_tsne[:, 0], train_pos_tsne[:, 1], c='blue', marker='o', alpha=0.5, label='原始正样本')
    
    # 绘制原始负样本
    plt.scatter(train_neg_tsne[:, 0], train_neg_tsne[:, 1], c='red', marker='x', alpha=0.5, label='原始负样本')
    
    # 绘制边界样本（增强数据集的正例）
    plt.scatter(aug_pos_tsne[:, 0], aug_pos_tsne[:, 1], c='cyan', marker='*', s=100, alpha=0.7, label='边界样本')
    
    # 绘制合成的outlier（增强数据集的负例）
    plt.scatter(aug_neg_tsne[:, 0], aug_neg_tsne[:, 1], c='magenta', marker='+', s=100, alpha=0.7, label='合成的outlier')
    
    # 添加图例和标题
    plt.legend(fontsize=12)
    plt.title('原始样本、边界样本和合成outlier的t-SNE可视化', fontsize=16)
    plt.tight_layout()
    
    # 保存图像
    plt.savefig(os.path.join(output_dir, 'outliers_visualization.png'), dpi=300)
    plt.close()
    
    # 创建热力图可视化样本密度
    plt.figure(figsize=(20, 5))
    
    # 原始正样本密度
    plt.subplot(1, 4, 1)
    sns.kdeplot(x=train_pos_tsne[:, 0], y=train_pos_tsne[:, 1], cmap="Blues", fill=True)
    plt.title('原始正样本密度', fontsize=14)
    
    # 原始负样本密度
    plt.subplot(1, 4, 2)
    sns.kdeplot(x=train_neg_tsne[:, 0], y=train_neg_tsne[:, 1], cmap="Reds", fill=True)
    plt.title('原始负样本密度', fontsize=14)
    
    # 边界样本密度
    plt.subplot(1, 4, 3)
    sns.kdeplot(x=aug_pos_tsne[:, 0], y=aug_pos_tsne[:, 1], cmap="Greens", fill=True)
    plt.title('边界样本密度', fontsize=14)
    
    # 合成outlier密度
    plt.subplot(1, 4, 4)
    sns.kdeplot(x=aug_neg_tsne[:, 0], y=aug_neg_tsne[:, 1], cmap="Purples", fill=True)
    plt.title('合成outlier密度', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'density_visualization.png'), dpi=300)
    plt.close()
    
    # 可视化边界样本和对应的outlier之间的关系
    plt.figure(figsize=(12, 10))
    
    # 绘制边界样本
    plt.scatter(aug_pos_tsne[:, 0], aug_pos_tsne[:, 1], c='cyan', marker='*', s=100, alpha=0.7, label='边界样本')
    
    # 绘制合成的outlier
    plt.scatter(aug_neg_tsne[:, 0], aug_neg_tsne[:, 1], c='magenta', marker='+', s=100, alpha=0.7, label='合成的outlier')
    
    # 绘制边界样本和对应outlier之间的连线
    for i in range(min(100, len(aug_pos_tsne))):  # 限制连线数量以避免图像过于混乱
        plt.plot([aug_pos_tsne[i, 0], aug_neg_tsne[i, 0]], 
                 [aug_pos_tsne[i, 1], aug_neg_tsne[i, 1]], 
                 'k-', alpha=0.1)
    
    plt.legend(fontsize=12)
    plt.title('边界样本和对应合成outlier的关系', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'boundary_outlier_pairs.png'), dpi=300)
    plt.close()
    
    print(f"可视化结果已保存到 {output_dir} 目录")

def main():
    # 创建输出目录
    output_dir = "reward_model_results_combined"  # 更新输出目录名称以反映使用了组合数据
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载特征
    print("加载特征文件...")
    
    # 加载合并的特征文件
    #test_features = np.load("/nobackup2/taoleitian/rm/embeddings/qwen_instruct/test_2K_MathQwen25.npy")
    #train_features = np.load("/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_10K_AceMath.npy")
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
    
    # 设置outliers参数
    outlier_params = {
        'k': 2048,  # 设置为GPU版本Faiss支持的最大k值
        'm': 500,
        'num_outliers_per_boundary': 50,
        'std': 0.01,
        'top_n': 5,  # 对每个边界样本选择得分最高的5个outliers
        'lambda_weight': 1.0  # 设置lambda_weight为2.0，增加正样本距离的权重
    }
    
    # 生成用于可视化的outliers
    print("\n生成用于可视化的outliers...")
    augmented_train_positive, augmented_train_negative = generate_outliers_for_training(
        train_positive_last_layer, 
        train_negative_last_layer, 
        **outlier_params
    )
    
    # 可视化outliers和positive samples
    print("\n可视化outliers和positive samples...")
    visualize_outliers_and_positives(
        train_positive_last_layer,
        train_negative_last_layer,
        augmented_train_positive,
        augmented_train_negative,
        output_dir=os.path.join(output_dir, "visualizations")
    )
    
    # 是否使用早停
    use_early_stopping = True  # 设置为False可以禁用早停功能
    
    # 是否同时使用原始训练数据和生成的outliers
    use_original_data = True  # 设置为True表示同时使用原始训练数据和生成的outliers
    
    # 训练奖励模型（使用outliers）
    print("\n开始训练Bradley-Terry奖励模型...")
    model, history = train_reward_model_with_outliers(
        train_positive_last_layer, 
        train_negative_last_layer,
        batch_size=128,
        epochs=100,
        lr=1e-5,
        hidden_dim=512,
        dropout_rate=0.3,
        output_dir=output_dir,
        outlier_params=outlier_params,
        use_early_stopping=use_early_stopping,  # 传入早停参数
        use_original_data=use_original_data  # 传入是否使用原始数据的参数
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