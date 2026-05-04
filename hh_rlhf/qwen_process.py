import json

def split_jsonl(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    new_items = []

    for line in lines:
        item = json.loads(line)
        question = item.get("question", "")
        question = "### System: You are a math expert. Please reason step by step, and check your final answer inside \\boxed{}.\nUser: " + question + "\n\nAssistant:"
        answer = item.get("answer", "")
        outputs = item.get("code", [])  # 假设代码部分存储在 "code" key
        preds = item.get("pred", [])  # 假设预测结果存储在 "pred" key
        scores = item.get("score", [])  # 假设得分存储在 "score" key

        # 确保 outputs, preds, scores 长度一致
        num_outputs = min(len(outputs), len(preds), len(scores))

        for i in range(num_outputs):
            new_item = {
                "input": question,
                "answer": answer,
                "output": outputs[i],
                "pred": preds[i],
                "score": scores[i]
            }
            new_items.append(new_item)

    with open(output_file, 'w', encoding='utf-8') as f:
        for item in new_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

# 示例用法
split_jsonl("/u/l/e/leitiantao/public/npos/Qwen2.5-Math/evaluation/outputs/Qwen/Qwen2.5-7B-Instruct/math_eval/math/test_qwen25-math-cot_-1_seed0_t1.0_s0_e-1.jsonl", "/u/l/e/leitiantao/public/npos/rm_eval/qwen_output.jsonl")
