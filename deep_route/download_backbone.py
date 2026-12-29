#!/usr/bin/env python3
"""
下载一个预训练 SMILES 模型到本地文件夹（只需要在有网络时做一次）。

用法：
    python deep_route/download_backbone.py --name huggingface/CodeBERTa-small-v1 --out models_cb

生成 models_cb/ 后：
- 上传成 Kaggle Dataset（例如 b1-codeberta-small），
- 训练时用 --backbone /kaggle/input/b1-codeberta-small 且加 --offline，
- 这样训练、测试都不需要网络。
"""

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="huggingface/CodeBERTa-small-v1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.name, use_fast=True)
    tok.save_pretrained(out)
    model = AutoModel.from_pretrained(args.name)
    model.save_pretrained(out)
    print("saved tokenizer + model to", out)


if __name__ == "__main__":
    main()
