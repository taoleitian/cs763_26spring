import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from tqdm import tqdm
import math

# --------------------------
# 数据集和奖励模型定义
# --------------------------
class BradleyTerryDataset(Dataset):
    def __init__(self, positive_features, negative_features, num_pairs=None):
        self.positive_features = positive_features
        self.negative_features = negative_features
        assert len(positive_features) == len(negative_features), "正负样本数量必须相同"
        self.indices = list(range(len(positive_features)))
        if num_pairs is not None and num_pairs < len(self.indices):
            self.indices = self.indices[:num_pairs]
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        index = self.indices[idx]
        return self.positive_features[index], self.negative_features[index]

class RewardModel(nn.Module):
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
    logits = reward_pos - reward_neg
    loss = -torch.mean(torch.log(torch.sigmoid(logits)))
    return loss

def train_reward_model(train_positive, train_negative, val_positive=None, val_negative=None, 
                       batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2, 
                       early_stopping_patience=5, output_dir="reward_model_results", num_pairs=None):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    if val_positive is None or val_negative is None:
        val_ratio = 0.1
        val_size = int(len(train_positive) * val_ratio)
        val_positive, train_positive = train_positive[-val_size:], train_positive[:-val_size]
        val_negative, train_negative = train_negative[-val_size:], train_negative[:-val_size]
    
    train_dataset = BradleyTerryDataset(train_positive, train_negative, num_pairs=num_pairs)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataset = BradleyTerryDataset(val_positive, val_negative, num_pairs=num_pairs // 10 if num_pairs else None)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    input_dim = train_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    
    print(f"开始训练，共{epochs}个epoch，每个epoch约{len(train_loader)}个batch")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for pos_inputs, neg_inputs in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            pos_inputs, neg_inputs = pos_inputs.to(device), neg_inputs.to(device)
            reward_pos = model(pos_inputs)
            reward_neg = model(neg_inputs)
            loss = bradley_terry_loss(reward_pos, reward_neg)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * pos_inputs.size(0)
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for pos_inputs, neg_inputs in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                pos_inputs, neg_inputs = pos_inputs.to(device), neg_inputs.to(device)
                reward_pos = model(pos_inputs)
                reward_neg = model(neg_inputs)
                loss = bradley_terry_loss(reward_pos, reward_neg)
                val_loss += loss.item() * pos_inputs.size(0)
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pt"))
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('训练和验证损失曲线')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=300)
    plt.close()
    
    model.load_state_dict(torch.load(os.path.join(output_dir, "best_model.pt")))
    return model

# --------------------------
# 计算一组 transfer vector 的组内方差
# --------------------------
def compute_group_variance(transfer_vectors):
    # 采用各维度方差的均值作为组内方差
    var_per_dim = np.var(transfer_vectors, axis=0)
    group_variance = np.mean(var_per_dim)
    return group_variance

# --------------------------
# 采样多个组并挑选组内方差最低和最高的组
# --------------------------
def sample_groups_by_group_variance(pos_features, neg_features, group_size=1000, num_groups=50):
    """
    从所有样本中随机采样 num_groups 个组（每组 group_size 对样本），计算每组 transfer vector 的组内方差，
    返回方差最低和最高组的样本索引。
    """
    transfer_vectors = pos_features - neg_features
    all_indices = np.arange(len(transfer_vectors))
    group_infos = []  # 存储 (group_indices, group_variance)
    
    for _ in range(num_groups):
        group_idx = np.random.choice(all_indices, group_size, replace=False)
        group_tv = transfer_vectors[group_idx]
        group_var = compute_group_variance(group_tv)
        group_infos.append((group_idx, group_var))
    
    group_infos.sort(key=lambda x: x[1])
    low_group_idx = group_infos[0][0]    # 组内方差最低
    high_group_idx = group_infos[-1][0]  # 组内方差最高
    
    print(f"低组内方差组，方差值: {group_infos[0][1]:.4f}")
    print(f"高组内方差组，方差值: {group_infos[-1][1]:.4f}")
    return low_group_idx, high_group_idx

# --------------------------
# Best-of-1 评估函数
# --------------------------
def evaluate_best_of_1(model, test_features, scores=None, output_dir="best_of_1_results"):
    """
    仅计算 best-of-1 的准确率，即对于每个样本，
    选取模型输出奖励值最高的响应，判断其对应的标签是否为正例。
    
    参数:
      - test_features: numpy 数组，形状为 [n_samples, n_responses, dim]
      - scores: 二值标签数组，形状为 [n_samples, n_responses]，第一响应为正例时置 1，其他为 0（默认）
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    n_samples, n_responses, feature_dim = test_features.shape
    print(f"样本数: {n_samples}, 每个样本响应数: {n_responses}, 特征维度: {feature_dim}")
    
    # 如果未提供 scores，默认每个样本的第一个响应为正例
    if scores is None:
        scores = np.zeros((n_samples, n_responses), dtype=int)
        scores[:, 0] = 1
    
    correct_count = 0
    all_rewards = []
    
    print("计算每个样本中各响应的奖励值...")
    for i in tqdm(range(n_samples)):
        sample_rewards = []
        for j in range(n_responses):
            feature = test_features[i, j]
            reward = model(torch.FloatTensor(feature).unsqueeze(0).to(device)).item()
            sample_rewards.append(reward)
        all_rewards.append(sample_rewards)
        
        # best-of-1: 取奖励最高的响应
        best_idx = np.argmax(sample_rewards)
        if scores[i, best_idx] == 1:
            correct_count += 1
    
    accuracy = correct_count / n_samples
    print(f"Best-of-1 准确率: {accuracy:.4f} (基于 {n_samples} 个样本)")
    
    # 保存结果到文件
    with open(os.path.join(output_dir, "best_of_1_accuracy.txt"), "w") as f:
        f.write(f"Best-of-1 准确率: {accuracy:.4f} (基于 {n_samples} 个样本)\n")
    
    return accuracy

# --------------------------
# 主流程：采样组、训练、评估
# --------------------------
def main():
    # 加载训练数据，假设数据格式为 (样本数, 2, n_layers, dim)
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_100k.npy")
    # 分离正例和负例
    train_positive_features = train_features[:, 0, :, :]
    train_negative_features = train_features[:, 1, :, :]
    last_layer_idx = -1
    pos_last = train_positive_features[:, last_layer_idx, :]
    neg_last = train_negative_features[:, last_layer_idx, :]
    
    print(f"训练集正例形状: {pos_last.shape}")
    print(f"训练集负例形状: {neg_last.shape}")
    
    # 采样多个组，并挑选组内方差最低和最高的组（每组 1000 对，采样 50 个组）
    low_group_idx, high_group_idx = sample_groups_by_group_variance(pos_last, neg_last, group_size=1000, num_groups=50)
    
    # 根据采样的索引获得低组内方差组和高组内方差组的正负样本
    low_pos = pos_last[low_group_idx]
    low_neg = neg_last[low_group_idx]
    high_pos = pos_last[high_group_idx]
    high_neg = neg_last[high_group_idx]
    
    # 分别训练奖励模型
    print("\n训练低组内方差组的奖励模型...")
    model_low = train_reward_model(low_pos, low_neg, batch_size=128, epochs=50, lr=1e-4,
                                   hidden_dim=512, dropout_rate=0., output_dir="reward_model_low")
    
    print("\n训练高组内方差组的奖励模型...")
    model_high = train_reward_model(high_pos, high_neg, batch_size=128, epochs=50, lr=1e-4,
                                    hidden_dim=512, dropout_rate=0., output_dir="reward_model_high")
    
    # 加载多响应测试数据，假设格式为 [n_samples, n_responses, dim]
    multi_response_features = np.load("/nobackup2/taoleitian/rm/embeddings/qwen_multi_step/math_code_embeddings.npy")
    if len(multi_response_features.shape) == 4:
        multi_response_features = multi_response_features[:, :, -1, :]
    
    print("\n评估低组内方差组模型（Best-of-1）...")
    accuracy_low = evaluate_best_of_1(model_low, multi_response_features, output_dir="best_of_1_low")
    
    print("\n评估高组内方差组模型（Best-of-1）...")
    accuracy_high = evaluate_best_of_1(model_high, multi_response_features, output_dir="best_of_1_high")
    
    print("\n总结结果：")
    print(f"低组内方差组模型 Best-of-1 准确率: {accuracy_low:.4f}")
    print(f"高组内方差组模型 Best-of-1 准确率: {accuracy_high:.4f}")

if __name__ == "__main__":
    main()
