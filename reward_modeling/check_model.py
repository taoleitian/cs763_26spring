import torch
import os
from pprint import pprint

# 加载模型
model_path = '/nobackup2/taoleitian/rm/vae_results/hh_rlhf/llama_sft_10k/best_model.pt'

print(f"检查模型文件是否存在: {os.path.exists(model_path)}")
print(f"模型文件大小: {os.path.getsize(model_path) / (1024*1024):.2f} MB")

try:
    print("正在加载模型...")
    model = torch.load(model_path, map_location='cpu')
    print("模型加载成功！")

    # 打印模型结构
    print("\n模型结构:")
    if isinstance(model, dict):
        print("\n模型包含的键:")
        for key in model.keys():
            print(f"- {key}")
            if isinstance(model[key], torch.nn.Module):
                print(f"  类型: {type(model[key]).__name__}")
                print(f"  结构: {model[key]}")
            elif isinstance(model[key], torch.Tensor):
                print(f"  类型: Tensor")
                print(f"  形状: {model[key].shape}")
    else:
        print(f"模型类型: {type(model).__name__}")
        print(f"模型结构: {model}")

    # 打印模型参数信息
    if isinstance(model, torch.nn.Module):
        total_params = sum(p.numel() for p in model.parameters())
        print(f"\n总参数量: {total_params:,}")
    elif isinstance(model, dict):
        for key, value in model.items():
            if isinstance(value, torch.nn.Module):
                total_params = sum(p.numel() for p in value.parameters())
                print(f"\n{key} 参数量: {total_params:,}")

except Exception as e:
    print(f"加载模型时出错: {str(e)}") 