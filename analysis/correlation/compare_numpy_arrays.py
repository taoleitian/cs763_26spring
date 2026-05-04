#!/usr/bin/env python3
import numpy as np
import os
import sys

def compare_arrays(file1, file2, slice_notation=None):
    """
    比较两个NumPy数组文件，检查它们是否完全相同
    
    参数:
    file1: 第一个NumPy文件路径
    file2: 第二个NumPy文件路径
    slice_notation: 应用于第一个文件的切片表达式，格式为字符串，例如 "[:,:,-1,:]"
    
    返回:
    bool: 两个数组是否完全相同
    """
    print(f"正在加载第一个文件: {file1}")
    try:
        array1 = np.load(file1)
        print(f"第一个数组形状: {array1.shape}")
        
        if slice_notation:
            print(f"应用切片: {slice_notation}")
            # 使用exec执行切片操作
            exec(f"global sliced_array1; sliced_array1 = array1{slice_notation}")
            array1 = sliced_array1
            print(f"切片后形状: {array1.shape}")
    except Exception as e:
        print(f"加载第一个文件时出错: {e}")
        return False
    
    print(f"正在加载第二个文件: {file2}")
    try:
        array2 = np.load(file2)
        print(f"第二个数组形状: {array2.shape}")
    except Exception as e:
        print(f"加载第二个文件时出错: {e}")
        return False
    
    # 调整数组维度以便比较
    print("调整数组维度以便比较...")
    
    # 如果第二个数组有多余的维度为1，则将其压缩
    array2_adjusted = np.squeeze(array2)
    print(f"调整后第二个数组形状: {array2_adjusted.shape}")
    
    # 如果调整后的形状仍然不同，尝试扩展第一个数组的维度
    if array1.shape != array2_adjusted.shape:
        if array2_adjusted.ndim > array1.ndim:
            print("尝试扩展第一个数组的维度...")
            array1_adjusted = array1
            for i in range(array2_adjusted.ndim - array1.ndim):
                array1_adjusted = np.expand_dims(array1_adjusted, axis=-1)
            print(f"扩展后第一个数组形状: {array1_adjusted.shape}")
        else:
            array1_adjusted = array1
    else:
        array1_adjusted = array1
    
    # 检查调整后的形状是否相同
    if array1_adjusted.shape != array2_adjusted.shape:
        print(f"调整后形状仍不同: {array1_adjusted.shape} vs {array2_adjusted.shape}")
        
        # 尝试通过广播进行比较
        print("尝试通过广播机制进行比较...")
        try:
            if array1_adjusted.size != array2_adjusted.size:
                print("数组元素数量不同，无法进行精确比较")
                return False
                
            # 重塑两个数组为一维以便比较元素值
            array1_flat = array1_adjusted.flatten()
            array2_flat = array2_adjusted.flatten()
            print(f"展平后形状: {array1_flat.shape} vs {array2_flat.shape}")
            
            array1 = array1_flat
            array2 = array2_flat
        except Exception as e:
            print(f"广播比较失败: {e}")
            return False
    else:
        array1 = array1_adjusted
        array2 = array2_adjusted
    
    # 检查所有元素是否相同
    are_equal = np.array_equal(array1, array2)
    
    if are_equal:
        print("两个数组完全相同！")
    else:
        # 计算差异统计信息
        if array1.size > 0:
            abs_diff = np.abs(array1 - array2)
            max_diff = np.max(abs_diff)
            mean_diff = np.mean(abs_diff)
            num_diff = np.sum(array1 != array2)
            percent_diff = (num_diff / array1.size) * 100
            
            print(f"数组不同！")
            print(f"不同元素数量: {num_diff}/{array1.size} ({percent_diff:.4f}%)")
            print(f"最大绝对差值: {max_diff}")
            print(f"平均绝对差值: {mean_diff}")
            
            # 打印一些不同的元素位置
            if num_diff > 0:
                diff_indices = np.where(array1 != array2)
                print("\n前5个不同的元素样本:")
                for i in range(min(5, len(diff_indices[0]))):
                    idx = tuple(diff_indices[j][i] for j in range(len(diff_indices)))
                    print(f"位置 {idx}:")
                    print(f"  第一个数组: {array1[idx]}")
                    print(f"  第二个数组: {array2[idx]}")
    
    return are_equal

if __name__ == "__main__":
    file1 = "/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/last20_token/train_100k.npy"
    file2 = "/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train.npy"
    slice_notation = "[:,:,-1,:]"
    
    # 检查文件是否存在
    if not os.path.exists(file1):
        print(f"错误: 文件不存在: {file1}")
        sys.exit(1)
    if not os.path.exists(file2):
        print(f"错误: 文件不存在: {file2}")
        sys.exit(1)
    
    print("=== NumPy数组比较 ===")
    result = compare_arrays(file1, file2, slice_notation)
    
    if result:
        print(f"\n结论: {file1} 的切片 {slice_notation} 与 {file2} 完全相同。")
    else:
        print(f"\n结论: {file1} 的切片 {slice_notation} 与 {file2} 不同。") 