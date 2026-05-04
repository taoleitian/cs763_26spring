import os
import numpy as np
import argparse
import datetime

def set_seed(seed):
    """
    设置随机种子以确保实验可重复性
    """
    np.random.seed(seed)
    print(f"随机种子设置为 {seed}")

def select_samples(input_file, output_file, num_samples, seeds, layer_idx=-1):
    """
    从输入文件中根据指定的seeds选择指定数量的样本
    
    参数:
        input_file: 输入文件路径
        output_file: 输出文件路径
        num_samples: 每个seed选择的样本数量
        seeds: 随机种子列表
        layer_idx: 要选择的层索引，默认为最后一层
    """
    print(f"加载输入文件: {input_file}")
    data = np.load(input_file)
    print(f"输入数据形状: {data.shape}")
    
    # 确保数据维度正确
    if len(data.shape) != 4:
        raise ValueError(f"输入数据维度应为4 (样本数, 正/负例, 层数, 特征维度)，但实际为 {len(data.shape)}")
    
    # 获取所有可用的样本索引
    total_samples = data.shape[0]
    all_indices = np.arange(total_samples)
    
    # 存储所有选中的样本
    selected_samples = []
    
    # 对每个seed选择样本
    for seed in seeds:
        print(f"\n使用seed {seed} 选择样本...")
        set_seed(seed)
        
        # 随机选择样本索引
        selected_indices = np.random.choice(all_indices, num_samples, replace=False)
        
        # 获取选中的样本
        selected_data = data[selected_indices]
        print(f"使用seed {seed} 选择的样本形状: {selected_data.shape}")
        
        selected_samples.append(selected_data)
    
    # 合并所有选中的样本
    combined_samples = np.concatenate(selected_samples, axis=0)
    print(f"\n合并后的样本形状: {combined_samples.shape}")
    
    # 保存结果
    print(f"\n保存结果到: {output_file}")
    np.save(output_file, combined_samples)
    
    # 保存选择配置
    config_file = os.path.splitext(output_file)[0] + "_config.txt"
    with open(config_file, "w") as f:
        f.write("样本选择配置\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"输入文件: {input_file}\n")
        f.write(f"输出文件: {output_file}\n")
        f.write(f"每个seed选择的样本数量: {num_samples}\n")
        f.write(f"使用的seeds: {seeds}\n")
        f.write(f"选择的层索引: {layer_idx}\n")
        f.write(f"选择时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"\n原始数据形状: {data.shape}\n")
        f.write(f"选择后的数据形状: {combined_samples.shape}\n")
    
    print(f"配置已保存到: {config_file}")

def main():
    parser = argparse.ArgumentParser(description='从训练数据中选择指定数量的样本')
    parser.add_argument('--input_file', type=str, 
                        default='/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/train_10k.npy',
                        help='输入文件路径')
    parser.add_argument('--output_file', type=str, default='/nobackup2/taoleitian/rm/vae_results/hh_rlhf/llama_sft_10k/seeds_samples/10k_4.npy',
                        help='输出文件路径')
    parser.add_argument('--num_samples', type=int, default=1000,
                        help='每个seed选择的样本数量')
    parser.add_argument('--seeds', type=int, nargs='+', default=[4],
                        help='随机种子列表')
    parser.add_argument('--layer_idx', type=int, default=-1,
                        help='要选择的层索引，默认为最后一层')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    # 选择样本
    select_samples(
        args.input_file,
        args.output_file,
        args.num_samples,
        args.seeds,
        args.layer_idx
    )

if __name__ == "__main__":
    main() 