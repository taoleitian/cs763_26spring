import json
from datasets import load_dataset
from pathlib import Path

def process_dataset():
    # 加载数据集
    dataset = load_dataset("Dahoas/full-hh-rlhf")
    
    # 创建输出目录
    output_dir = Path("/u/l/e/leitiantao/public/npos/dataset_process/ds_path/hh_rlhf/100k")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 处理训练集
    with open(output_dir / "train.jsonl", "w", encoding="utf-8") as f:
        for item in dataset['train']:
            json_line = {
                "prompt": item["prompt"],
                "chosen": item["chosen"],
                "rejected": item["rejected"]
            }
            f.write(json.dumps(json_line, ensure_ascii=False) + "\n")
    
    # 处理测试集
    with open(output_dir / "test.jsonl", "w", encoding="utf-8") as f:
        for item in dataset['test']:
            json_line = {
                "prompt": item["prompt"],
                "chosen": item["chosen"],
                "rejected": item["rejected"]
            }
            f.write(json.dumps(json_line, ensure_ascii=False) + "\n")
    
    print(f"处理完成！")
    print(f"训练集大小: {len(dataset['train'])}")
    print(f"测试集大小: {len(dataset['test'])}")

if __name__ == "__main__":
    process_dataset() 