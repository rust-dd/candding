#!/usr/bin/env python3
"""Dump per-layer hidden states for one text to bisect numerical mismatches."""

import argparse

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import AutoModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--out", default="layer_dump.safetensors")
    args = parser.parse_args()
    tokenizer_path = hf_hub_download(args.model, "tokenizer.json")
    tokenizer = Tokenizer.from_file(tokenizer_path)
    tokenizer.enable_truncation(max_length=args.max_length)
    encoding = tokenizer.encode(args.text)
    input_ids = torch.tensor([encoding.ids])
    model = AutoModel.from_pretrained(args.model, dtype=torch.float32).eval()
    with torch.no_grad():
        output = model(input_ids=input_ids, output_hidden_states=True)
    tensors = {f"hidden_{i}": h[0].contiguous() for i, h in enumerate(output.hidden_states)}
    tensors["input_ids"] = input_ids[0]
    save_file(tensors, args.out)
    print(f"wrote {args.out}: {len(output.hidden_states)} hidden states, {input_ids.shape[1]} tokens")


if __name__ == "__main__":
    main()
