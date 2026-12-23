"""L2 · 推理对比：同一个问题，看「原模型」和「LoRA 之后」的回答差多少

运行：
  .venv/bin/python lora_infer.py                          # 原模型（训前基线）
  .venv/bin/python lora_infer.py --adapter lora_adapter   # 挂上 LoRA 适配器（训后）
"""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_train import SYSTEM, find_model_path

BASE_DIR = Path(__file__).resolve().parent

# 6 道训练集里没有的题，用来检查「是真学会了分类」还是「背下了答案」
QUESTIONS = [
    "转专业需要什么条件？",
    "宿舍几点关门？",
    "推荐一首好听的歌",
    "缓考手续去哪里办？",
    "校车最晚一班几点？",
    "今天天气怎么样？",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="", help="适配器目录，不传就是原模型")
    ap.add_argument("--max-new", type=int, default=40)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(find_model_path())
    model = AutoModelForCausalLM.from_pretrained(find_model_path(), dtype=torch.float16).to(device)
    if args.adapter:
        adapter = args.adapter if Path(args.adapter).is_absolute() else str(BASE_DIR / args.adapter)
        model = PeftModel.from_pretrained(model, adapter)
        print("已加载适配器：", adapter)
    else:
        print("原模型（未挂适配器）")
    model.eval()

    for q in QUESTIONS:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False)
        ans = tok.decode(out[0][n_in:], skip_special_tokens=True).strip().replace("\n", " ")
        print(f"Q: {q}\nA: {ans}\n")


if __name__ == "__main__":
    main()
