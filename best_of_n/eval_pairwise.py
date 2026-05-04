import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm
import random
import argparse

# 设置随机种子，确保实验可重复性
def set_seed(seed=1000):
    """
    Set random seed for reproducibility
    
    Parameters:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed} for reproducibility")

class BradleyTerryDataset(Dataset):
    """
    Dataset for Bradley-Terry model.
    Pairs positive and negative examples by index.
    """
    def __init__(self, positive_features, negative_features, num_pairs=None):
        self.positive_features = positive_features
        self.negative_features = negative_features
        
        # Ensure equal number of positive and negative examples
        assert len(positive_features) == len(negative_features), "Number of positive and negative examples must be equal"
        
        # Pair by index, each positive example corresponds to a negative example with the same index
        self.indices = list(range(len(positive_features)))
        
        # If number of pairs is specified, only take the first num_pairs
        if num_pairs is not None and num_pairs < len(self.indices):
            self.indices = self.indices[:num_pairs]
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        index = self.indices[idx]
        return self.positive_features[index], self.negative_features[index]

class RewardModel(nn.Module):
    """
    Reward model that outputs a scalar reward value.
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
    Bradley-Terry model loss function.
    
    $$ loss = -\\mathbb{E}[\\log\\sigma(r_{pos} - r_{neg})] $$
    """
    logits = reward_pos - reward_neg
    loss = -torch.mean(torch.log(torch.sigmoid(logits)))
    return loss

def train_reward_model(train_positive, train_negative, val_positive, val_negative, 
                       batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2, 
                       early_stopping_patience=5, output_dir="reward_model_results", num_pairs=None):
    """
    Train a Bradley-Terry reward model.
    
    Parameters:
        train_positive: Training set positive examples.
        train_negative: Training set negative examples.
        val_positive: Validation set positive examples.
        val_negative: Validation set negative examples.
        batch_size: Batch size.
        epochs: Number of training epochs.
        lr: Learning rate.
        hidden_dim: Hidden layer dimension.
        dropout_rate: Dropout rate.
        early_stopping_patience: Early stopping patience.
        output_dir: Output directory.
        num_pairs: Number of training pairs, if None use all possible pairs.
        
    Returns:
        model: Trained model.
        history: Training history.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create datasets and data loaders
    train_dataset = BradleyTerryDataset(train_positive, train_negative, num_pairs)
    val_dataset = BradleyTerryDataset(val_positive, val_negative, num_pairs)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    input_dim = train_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate)
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_acc = 0.0
    best_val_loss = float('inf')
    best_val_auroc = 0.0
    patience_counter = 0
    best_model_state = None
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_auroc': []
    }
    
    print("\nStarting training...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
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
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        val_rewards_pos = []
        val_rewards_neg = []
        
        with torch.no_grad():
            for pos_batch, neg_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                pos_batch = pos_batch.to(device)
                neg_batch = neg_batch.to(device)
                
                reward_pos = model(pos_batch)
                reward_neg = model(neg_batch)
                val_rewards_pos.extend(reward_pos.cpu().numpy())
                val_rewards_neg.extend(reward_neg.cpu().numpy())
                
                loss = bradley_terry_loss(reward_pos, reward_neg)
                val_loss += loss.item() * pos_batch.size(0)
                val_correct += torch.sum(reward_pos > reward_neg).item()
                val_total += pos_batch.size(0)
        
        val_loss /= val_total
        val_accuracy = val_correct / val_total
        
        y_true = np.concatenate([np.ones(len(val_rewards_pos)), np.zeros(len(val_rewards_neg))])
        y_score = np.concatenate([val_rewards_pos, val_rewards_neg])
        val_auroc = roc_auc_score(y_true, y_score)
        
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        history['val_auroc'].append(val_auroc)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
              f"Val Acc: {val_accuracy:.4f}, Val AUROC: {val_auroc:.4f}")
        
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_val_loss = val_loss
            best_val_auroc = val_auroc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= early_stopping_patience:
            print(f"Early stopping triggered after {epoch+1} epochs")
            print(f"Best Val Loss: {best_val_loss:.4f}, Best Val Acc: {best_val_acc:.4f}, Best Val AUROC: {best_val_auroc:.4f}")
            model.load_state_dict(best_model_state)
            break
    
    if patience_counter < early_stopping_patience and best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Loaded best model from training")
    
    torch.save(best_model_state, os.path.join(output_dir, "reward_model.pt"))
    print(f"Best model saved to {os.path.join(output_dir, 'reward_model.pt')}")
    
    # 绘制训练历史
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training vs. Validation Loss')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    plt.plot(history['val_accuracy'], label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    plt.plot(history['val_auroc'], label='Val AUROC')
    plt.xlabel('Epoch')
    plt.ylabel('AUROC')
    plt.title('Validation AUROC')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_history.png"), dpi=300)
    
    return model, history

def evaluate_reward_model(model, test_positive, test_negative, output_dir="reward_model_eval"):
    """
    Evaluate reward model performance using test_features only.
    
    Parameters:
        model: Trained reward model.
        test_positive: Test set positive examples.
        test_negative: Test set negative examples.
        output_dir: Output directory.
        
    Returns:
        results: Dictionary containing evaluation metrics.
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    # 确保正负样本数量相同
    assert len(test_positive) == len(test_negative), "Test set must have equal number of positive and negative examples"
    
    test_positive_tensor = torch.tensor(test_positive, dtype=torch.float32).to(device)
    test_negative_tensor = torch.tensor(test_negative, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        rewards_positive = model(test_positive_tensor).cpu().numpy()
        rewards_negative = model(test_negative_tensor).cpu().numpy()
    
    correct_pairs = np.sum(rewards_positive > rewards_negative)
    pair_accuracy = correct_pairs / len(test_positive)
    
    y_true = np.concatenate([np.ones(len(test_positive)), np.zeros(len(test_negative))])
    y_score = np.concatenate([rewards_positive, rewards_negative])
    auroc = roc_auc_score(y_true, y_score)
    
    # 绘制奖励值分布
    plt.figure(figsize=(10, 6))
    plt.hist(rewards_positive, bins=50, alpha=0.5, label='Positive')
    plt.hist(rewards_negative, bins=50, alpha=0.5, label='Negative')
    plt.xlabel('Reward Value')
    plt.ylabel('Frequency')
    plt.title('Test Set Reward Distribution')
    plt.legend()
    plt.savefig(os.path.join(output_dir, "reward_distribution.png"), dpi=300)
    
    # 绘制ROC曲线
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, label=f'AUROC = {auroc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.savefig(os.path.join(output_dir, "roc_curve.png"), dpi=300)
    
    results = {
        'pair_accuracy': pair_accuracy,
        'auroc': auroc,
        'correct_pairs': correct_pairs,
        'total_pairs': len(test_positive)
    }
    
    with open(os.path.join(output_dir, "evaluation_results.txt"), 'w') as f:
        f.write("Reward Model Evaluation Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Pairwise Comparison Accuracy: {pair_accuracy:.4f}\n")
        f.write(f"AUROC: {auroc:.4f}\n")
        f.write(f"Correctly Predicted Pairs: {correct_pairs} / {len(test_positive)}\n")
    
    print(f"Evaluation results saved to '{output_dir}/evaluation_results.txt'")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Reward Model Training and Evaluation using test_features only')
    parser.add_argument('--seed', type=int, default=100, help='Random seed')
    parser.add_argument('--n_known_pairs', type=int, default=100, help='Number of known positive-negative pairs from training set')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden layer dimension')
    parser.add_argument('--dropout_rate', type=float, default=0.0, help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--epochs', type=int, default=100, help='Maximum number of training epochs')
    parser.add_argument('--output_dir', type=str, default="reward_model_results", help='Output directory')
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    # 加载特征文件
    print("Loading feature files...")
    train_features = np.load('/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_100k.npy')
    test_features = np.load('/nobackup2/taoleitian/rm/embeddings/qwen_instruct/test_2K_MathQwen25.npy')
    print(f"Training set shape: {train_features.shape}")
    print(f"Test set shape: {test_features.shape}")
    
    # 提取正负样本
    train_positive_features = train_features[:, 0]
    train_negative_features = train_features[:, 1]
    test_positive_features = test_features[:, 0]
    test_negative_features = test_features[:, 1]
    
    # 使用最后一层特征
    last_layer_idx = -1
    train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
    train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    test_positive_last_layer = test_positive_features[:, last_layer_idx, :]
    test_negative_last_layer = test_negative_features[:, last_layer_idx, :]
    
    print("Using last layer features for training and evaluation")
    
    total_train_samples = len(train_positive_last_layer)
    print(f"Selecting {args.n_known_pairs} known positive-negative pairs from training set...")
    known_indices = np.random.choice(total_train_samples, args.n_known_pairs, replace=False)
    known_positives = train_positive_last_layer[known_indices]
    known_negatives = train_negative_last_layer[known_indices]
    
    # 使用test_features做评估
    print("\nTraining reward model on known pairs...")
    model, history = train_reward_model(
        known_positives,
        known_negatives,
        val_positive=test_positive_last_layer,
        val_negative=test_negative_last_layer,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout_rate,
        early_stopping_patience=args.patience,
        output_dir=args.output_dir,
        num_pairs=None
    )
    
    print("\nEvaluating reward model using test_features only...")
    evaluate_reward_model(
        model,
        test_positive_last_layer,
        test_negative_last_layer,
        output_dir=os.path.join(args.output_dir, "eval")
    )

if __name__ == "__main__":
    main()
