#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import argparse
from tqdm import tqdm

def convert_to_rm_eval(input_file, output_file):
    """
    将原始jsonl文件转换为新的格式。
    对于每个item，"question"改成"input"，然后保存所有的code作为"output"和对应的score。
    
    Args:
        input_file: 输入文件路径
        output_file: 输出文件路径
    """
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        # 逐行读取输入文件
        for line in tqdm(f_in, desc="处理数据"):
            try:
                data = json.loads(line)
                
                # 检查数据格式是否正确
                if "question" not in data or "code" not in data or "score" not in data:
                    print(f"警告: 数据格式不正确，跳过: {line[:100]}...")
                    continue
                
                # 创建新的数据结构
                codes = data["code"]
                scores = data["score"]
                
                # 确保codes和scores长度相同
                if len(codes) != len(scores):
                    print(f"警告: codes和scores长度不匹配，跳过: {line[:100]}...")
                    continue
                
                # 保存所有的code和对应的score
                for idx in range(len(codes)):
                    new_data = {
                        "input": "### System: You are a math expert. Please reason step by step, and check your final answer inside \\boxed{}.\nUser:" + data["question"] + "\n\nAssistant:",
                        "output": codes[idx],
                        "score": scores[idx]
                    }
                    
                    # 写入输出文件
                    f_out.write(json.dumps(new_data, ensure_ascii=False) + '\n')
                
            except json.JSONDecodeError:
                print(f"警告: JSON解析错误，跳过: {line[:100]}...")
                continue
            except Exception as e:
                print(f"处理时出错: {str(e)}, 跳过: {line[:100]}...")
                continue

def main():
    parser = argparse.ArgumentParser(description='将原始jsonl文件转换为新的格式')
    parser.add_argument('--input', type=str, default='/u/l/e/leitiantao/public/npos/Qwen2.5-Math/evaluation/outputs/nobackup2/taoleitian/rm/checkpoint/qwen_math_base/sft/100k_math/model_100k/math_eval/olympiadbench/test_qwen25-math-cot_-1_seed0_t1.0_s0_e-1.jsonl',
                        help='输入文件路径')
    parser.add_argument('--output', type=str, default='/u/l/e/leitiantao/public/npos/dataset_process/ds_path/eval_set/olympiadbench/olympiadbench.jsonl',
                        help='输出文件路径')
    args = parser.parse_args()
    
    print(f"开始转换: {args.input} -> {args.output}")
    convert_to_rm_eval(args.input, args.output)
    print("转换完成!")

if __name__ == "__main__":
    main() 