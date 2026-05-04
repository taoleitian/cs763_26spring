import torch
from safetensors import safe_open
import os

# 检查是否有可用的GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')

# 加载reward model权重
reward_model = torch.load('/nobackup2/taoleitian/rm/checkpoint/qwen_math_base/rm/lp_ft/lp/base_100k/reward_model_results_100k/final_model.pt')
# 确保reward model在正确的设备上
reward_model = {k: v.to(device) for k, v in reward_model.items()}
print('Reward Model 形状:', reward_model['model.0.weight'].shape)

# 加载LLM权重
llm_path = '/nobackup2/taoleitian/rm/checkpoint/qwen_math_base/rm/lp_ft/lp/base_100k'
with safe_open(os.path.join(llm_path, 'model-00003-of-00003.safetensors'), framework='pt') as f:
    # 读取所有权重
    llm_weights = {}
    for key in f.keys():
        llm_weights[key] = f.get_tensor(key).to(device)
    
    # 替换score.weight
    llm_weights['score.weight'] = reward_model['model.0.weight']
    
    # 保存替换后的模型
    output_path = os.path.join(llm_path, 'model-00003-of-00003_with_rm_score.safetensors')
    from safetensors.torch import save_file
    save_file(llm_weights, output_path)
    print(f'\n已保存替换后的模型到: {output_path}')

# 加载保存的模型进行对比
print('\n开始加载保存的模型进行对比...')
with safe_open(output_path, framework='pt') as f:
    saved_weights = {}
    for key in f.keys():
        saved_weights[key] = f.get_tensor(key).to(device)

# 对比score.weight
print('\n对比score.weight:')
print('原始reward model shape:', reward_model['model.0.weight'].shape)
print('保存的模型shape:', saved_weights['score.weight'].shape)
print('权重是否完全相等:', torch.allclose(reward_model['model.0.weight'], saved_weights['score.weight']))
print('权重差异的最大值:', torch.max(torch.abs(reward_model['model.0.weight'] - saved_weights['score.weight'])))