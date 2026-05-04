import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer
from train.train_bt_reward_model import RewardModel

def get_embedding(text, model, tokenizer, device):
    """获取单个文本的embedding，与embedding_2k.py保持一致的处理方式"""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=8192
    ).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs).hidden_states
        last_tokens = inputs['attention_mask'].sum(dim=1) - 1
        batch_size = last_tokens.size(0)
        
        # 获取最后一层的特征
        last_layer = outputs[-1]
        
        # 使用索引操作一次性获取所有特征
        batch_indices = torch.arange(batch_size, device=device)
        last_tokens_features = last_layer[batch_indices, last_tokens]
        
        # 添加层维度，但只有一层
        features = last_tokens_features.unsqueeze(1)  # 形状变为 [batch_size, 1, feature_dim]
        
        # 将特征转换为float32类型
        features = features.float()
    
    return features

def main():
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 加载模型和tokenizer
    model_name = "/nobackup2/taoleitian/rm/checkpoint/qwen_math_base/rm/lp_ft/lp/base_100k"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        output_hidden_states=True,
    ).to(device)
    model.eval()
    
    # 加载训练好的reward model
    reward_model_path = "/u/l/e/leitiantao/public/npos/reward_model_results_100k/final_model.pt"
    input_dim = 3584  # 请根据您的embedding维度调整
    reward_model = RewardModel(input_dim=input_dim, hidden_dim=256, dropout_rate=0.0, num_layers=1)
    reward_model.load_state_dict(torch.load(reward_model_path))
    reward_model.to(device)
    reward_model.eval()
    
    # 测试prompt
    prompt = "### System: You are a math expert. Please reason step by step, and check your final answer inside \\boxed{}.\nUser:What is the positive difference between the greatest and the least member of the set $\\left\\{\\frac{3}{7},\\frac{4}{3},\\frac{11}{8},\\frac{6}{16}\\right\\}$? Express your answer in simplest form.\n\nAssistant:To find the positive difference between the greatest and the least member of the set \\(\\left\\{\\frac{3}{7}, \\frac{4}{3}, \\frac{11}{8}, \\frac{6}{16}\\right\\}\\), we first need to convert each fraction to a decimal form for easier comparison.\n\n1. Convert \\(\\frac{3}{7}\\):\n\\[\n\\frac{3}{7} \\approx 0.4286\n\\]\n\n2. Convert \\(\\frac{4}{3}\\):\n\\[\n\\frac{4}{3} \\approx 1.3333\n\\]\n\n3. Convert \\(\\frac{11}{8}\\):\n\\[\n\\frac{11}{8} = 1.375\n\\]\n\n4. Convert \\(\\frac{6}{16}\\):\n\\[\n\\frac{6}{16} = \\frac{3}{8} = 0.375\n\\]\n\nNext, we compare the decimal values:\n\\[\n0.375, 0.4286, 1.3333, 1.375\n\\]\n\nFrom these values, we identify:\n- The least value: \\(0.375\\)\n- The greatest value: \\(1.375\\)\n\nNow, we calculate the positive difference between the greatest and the least values:\n\\[\n1.375 - 0.375 = 1.000 = 1\n\\]\n\nThus, the positive difference between the greatest and the least member of the set is:\n\\[\n\\boxed{1}\n\\]"
    print(f"\n测试prompt: {prompt}")
    
    # 获取embedding
    embedding = get_embedding(prompt, model, tokenizer, device)
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding dtype: {embedding.dtype}")
    
    # 预测reward
    with torch.no_grad():
        reward = reward_model(embedding)
        reward = reward.item()
    
    print(f"预测的reward值: {reward:.4f}")

if __name__ == "__main__":
    main() 