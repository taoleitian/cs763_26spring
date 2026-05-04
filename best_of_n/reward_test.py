import os
os.environ['CUDA_VISIBLE_DEVICES'] = "1,2,3,4"
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
from vllm import LLM, SamplingParams
import json
import torch
import numpy as np


llm = LLM(model="Qwen/Qwen2.5-Math-RM-72B",tensor_parallel_size=4, task="reward")
(output,) = llm.encode("Hello, my name is")

data = output.outputs.data
print(f"Data: {data!r}")