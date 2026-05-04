import os
import json
from datasets import load_dataset

os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
dataset = load_dataset("nvidia/AceMath-RM-Training-Data", split="train")

# 构建 qid -> {0: ..., 1: ...} 映射
qid_pairs = {}
for item in dataset:
    qid = item["qid"]
    label = item["label"]
    if qid not in qid_pairs:
        qid_pairs[qid] = {0: None, 1: None}
    if qid_pairs[qid][label] is None:
        qid_pairs[qid][label] = item

# 生成训练数据
formatted_data = []
i = 0
for qid, labels in qid_pairs.items():
    i += 1
    print(i)
    if None in labels.values():
        continue  # 跳过不完整配对
    if i > 100000:  # 到14000停止
        break    
    pos_item = labels[1]  # chosen
    neg_item = labels[0]  # rejected
    
    # 构建通用prompt（不含assistant回复）
    prompt = []
    for msg in pos_item["message"]:
        if msg["role"] == "assistant":
            break
        prefix = "### System:" if msg["role"] == "system" else "User:"
        prompt.append(f"{prefix} {msg['content']}")
    
    # 确保以User:结尾
    final_prompt = "\n".join(prompt).strip()
    if not final_prompt.endswith("User:"):
        final_prompt += "\n\nAssistant:"
    
    # 使用列表推导式提取回答
    chosen, rejected = [next(m["content"] for m in item["message"] if m["role"] == "assistant") 
                       for item in (pos_item, neg_item)]
    if chosen == rejected:
        continue
    
    formatted_data.append({
        "prompt": final_prompt,
        "chosen": chosen,
        "rejected": rejected
    })
    
    # if len(formatted_data) >= 2000:
    #     break

# 批量写入文件
output_path = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/math_100k/train.jsonl"
# 确保目录存在
os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, "w") as f:
    f.writelines(json.dumps(item) + "\n" for item in formatted_data)