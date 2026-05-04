#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import argparse
from collections import defaultdict

def load_jsonl(file_path):
    """加载jsonl文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def main():
    parser = argparse.ArgumentParser(description='计算best@n准确度')
    parser.add_argument('--eval_file', type=str, default='/u/l/e/leitiantao/public/npos/dataset_process/ds_path/acemath/qwen_math_multi_step/math_rm_eval.jsonl', help='评估文件路径')
    parser.add_argument('--rm_file', type=str, default='/u/l/e/leitiantao/public/npos/dataset_process/ds_path/qwen_base/qwen_math_base_rm_1k.jsonl', help='RM文件路径')
    parser.add_argument('--n_values', type=str, default='1', help='要计算的n值，用逗号分隔')
    args = parser.parse_args()
    
    print(f"加载评估文件: {args.eval_file}")
    eval_data = load_jsonl(args.eval_file)
    print(f"加载RM文件: {args.rm_file}")
    rm_data = load_jsonl(args.rm_file)
    
    print(f"评估数据条数: {len(eval_data)}")
    print(f"RM数据条数: {len(rm_data)}")
    
    n_values = [int(n) for n in args.n_values.split(',')]
    print(f"计算的n值: {n_values}")
    
    # 创建input到正确答案的映射
    input_to_correct_outputs = defaultdict(list)
    for item in eval_data:
        input_text = item['input']
        output_text = item['output']
        is_correct = item['score']
        input_to_correct_outputs[input_text].append((output_text, is_correct))
    
    # 按input分组RM数据
    input_to_rm_outputs = defaultdict(list)
    for item in rm_data:
        input_text = item['input']
        output_text = item['output']
        reward = item['reward']
        input_to_rm_outputs[input_text].append((output_text, reward))
    
    # 检查每个input是否有16个不同的output
    for input_text, outputs in input_to_rm_outputs.items():
        if len(outputs) != 16:
            print(f"警告: 输入 '{input_text[:50]}...' 有 {len(outputs)} 个输出，而不是16个")
    
    # 计算每个n值的准确度
    results = {}
    for n in n_values:
        correct_count = 0
        total_count = 0
        
        for input_text, rm_outputs in input_to_rm_outputs.items():
            if input_text not in input_to_correct_outputs:
                continue
            
            # 获取该input的所有正确答案
            correct_outputs = [output for output, is_correct in input_to_correct_outputs[input_text] if is_correct]
            if not correct_outputs:
                continue
            
            # 按reward排序并取前n个
            sorted_outputs = sorted(rm_outputs, key=lambda x: x[1], reverse=True)[:n]
            sorted_output_texts = [output for output, _ in sorted_outputs]
            
            # 检查前n个中是否有正确答案
            is_correct = any(correct_output in sorted_output_texts for correct_output in correct_outputs)
            
            if is_correct:
                correct_count += 1
            total_count += 1
        
        if total_count > 0:
            accuracy = correct_count / total_count
            results[f'best@{n}'] = accuracy
        else:
            results[f'best@{n}'] = 0.0
    
    print("\nBest@N准确度结果:")
    for n in n_values:
        print(f"best@{n}: {results[f'best@{n}']:.4f}")
    
    # 输出详细信息
    print("\n详细统计:")
    print(f"总问题数: {len(input_to_rm_outputs)}")
    print(f"有正确答案的问题数: {len([k for k in input_to_correct_outputs.keys() if any(is_correct for _, is_correct in input_to_correct_outputs[k])])}")
    print(f"可计算准确度的问题数: {total_count}")

if __name__ == "__main__":
    main() 