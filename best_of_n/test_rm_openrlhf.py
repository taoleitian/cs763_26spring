import os
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
import torch
from openrlhf.models import get_llm_for_sequence_regression
from transformers import AutoTokenizer

model_name = "/nobackup2/taoleitian/rm/checkpoint/qwen_base/rm/100k_sft/1k"  # Path to the model
device = "cuda" if torch.cuda.is_available() else "cpu"

# 使用OpenRLHF的方式加载模型
model = get_llm_for_sequence_regression(
    model_name,
    "reward",
    normalize_reward=False,
    use_flash_attention_2=False,
    bf16=True,
    value_head_prefix="value_head"
)
model = model.to(device)
model.eval()

print("OpenRLHF base model type:", type(model.base_model))
print("OpenRLHF base model config:", model.base_model.config)

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

conversation_str = "### System: You are a math expert. Please reason step by step, and check your final answer inside \\boxed{}.\nUser:What is the positive difference between the greatest and the least member of the set $\\left\\{\\frac{3}{7},\\frac{4}{3},\\frac{11}{8},\\frac{6}{16}\\right\\}$? Express your answer in simplest form.\n\nAssistant:To find the positive difference between the greatest and the least member of the set \\(\\left\\{\\frac{3}{7}, \\frac{4}{3}, \\frac{11}{8}, \\frac{6}{16}\\right\\}\\), we first need to compare these fractions. The steps are as follows:\n\n1. Convert each fraction to a decimal form for easier comparison.\n2. Identify the greatest and the least values from the decimal forms.\n3. Calculate the positive difference between these two values.\n\nLet's convert each fraction to a decimal:\n- \\(\\frac{3}{7} \\approx 0.428571\\)\n- \\(\\frac{4}{3} \\approx 1.333333\\)\n- \\(\\frac{11}{8} = 1.375\\)\n- \\(\\frac{6}{16} = \\frac{3}{8} = 0.375\\)\n\nNow, we compare the decimal values:\n- \\(0.375\\)\n- \\(0.428571\\)\n- \\(1.333333\\)\n- \\(1.375\\)\n\nThe greatest value is \\(1.375\\) and the least value is \\(0.375\\).\n\nNext, we calculate the positive difference between these two values:\n\\[\n1.375 - 0.375 = 1.000 = 1\n\\]\n\nTherefore, the positive difference between the greatest and the least member of the set is \\(\\boxed{1}\\)."

# 对输入进行编码
inputs = tokenizer(
    conversation_str,
    return_tensors="pt",
    add_special_tokens=False,
    padding=True,
    truncation=False
)

# 将输入移到正确的设备上
input_ids = inputs["input_ids"].to(device)
attention_mask = inputs["attention_mask"].to(device)

# 获取真实的最后一个token位置（考虑attention mask）
last_non_padded_idx = attention_mask[0].nonzero()[-1].item()
last_token_id = input_ids[0, last_non_padded_idx].item()
print(f"Last non-padded position: {last_non_padded_idx}")
print(f"Last token id: {last_token_id}")
print(f"Last token text: {tokenizer.decode([last_token_id])}")
print(f"Total sequence length: {input_ids.shape[1]}")

# 使用模型进行推理
with torch.no_grad():
    # 先用base_model获取hidden states
    base_outputs = model.base_model(input_ids, attention_mask, output_hidden_states=True)
    hidden_states = base_outputs.hidden_states[-1]  # 获取最后一层的hidden states
    last_token_hidden = hidden_states[0, last_non_padded_idx, :]  # 获取最后一个非padding token的特征
    
    # 再获取reward分数
    rewards = model(input_ids, attention_mask)
    print(f"Reward score: {rewards.item()}")
    print(f"Last token hidden shape: {last_token_hidden.shape}")
    print(f"Last token hidden states: {last_token_hidden[:10]}")  # 打印前10个维度作为示例 
