#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
将JSONL文件转换为Hugging Face Dataset格式并保存到磁盘
"""

import os
import argparse
from datasets import load_dataset, Dataset

def convert_jsonl_to_dataset(input_dir, output_dir):
    """
    将JSONL文件转换为Hugging Face Dataset格式并保存到磁盘
    
    Args:
        input_dir: 包含train.jsonl和test.jsonl的目录
        output_dir: 保存Dataset的目录
    """
    # 检查输入目录是否存在
    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"输入目录 {input_dir} 不存在")
    
    # 检查输入文件是否存在
    train_file = os.path.join(input_dir, "train.jsonl")
    test_file = os.path.join(input_dir, "test.jsonl")
    
    if not os.path.exists(train_file):
        raise FileNotFoundError(f"训练文件 {train_file} 不存在")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载训练数据
    print(f"正在加载训练数据: {train_file}")
    train_dataset = load_dataset("json", data_files=train_file)["train"]
    print(f"训练数据加载完成，共 {len(train_dataset)} 条记录")
    
    # 保存训练数据
    train_output_dir = os.path.join(output_dir, "train")
    print(f"正在保存训练数据到: {train_output_dir}")
    train_dataset.save_to_disk(train_output_dir)
    print("训练数据保存完成")
    
    # 如果测试文件存在，则加载并保存测试数据
    if os.path.exists(test_file):
        print(f"正在加载测试数据: {test_file}")
        test_dataset = load_dataset("json", data_files=test_file)["train"]
        print(f"测试数据加载完成，共 {len(test_dataset)} 条记录")
        
        # 保存测试数据
        test_output_dir = os.path.join(output_dir, "test")
        print(f"正在保存测试数据到: {test_output_dir}")
        test_dataset.save_to_disk(test_output_dir)
        print("测试数据保存完成")
    
    print(f"数据集转换完成，已保存到 {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="将JSONL文件转换为Hugging Face Dataset格式")
    parser.add_argument("--input_dir", type=str, required=True, help="包含train.jsonl和test.jsonl的目录")
    parser.add_argument("--output_dir", type=str, required=True, help="保存Dataset的目录")
    
    args = parser.parse_args()
    convert_jsonl_to_dataset(args.input_dir, args.output_dir)

if __name__ == "__main__":
    main() 