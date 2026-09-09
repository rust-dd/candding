#!/usr/bin/env python3
"""Dump per-layer hidden states for one text to bisect numerical mismatches."""

import argparse

import torch
from safetensors.torch import save_file
from transformers import AutoModel, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--out", default="layer_dump.safetensors")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    encoded = tokenizer(args.text, return_tensors="pt", truncation=True, max_length=args.max_length)
    with torch.no_grad():
        output = model(**encoded, output_hidden_states=True)
    tensors = {f"hidden_{i}": h[0].contiguous() for i, h in enumerate(output.hidden_states)}
    tensors["input_ids"] = encoded["input_ids"][0]
    save_file(tensors, args.out)
    print(f"wrote {args.out}: {len(output.hidden_states)} hidden states, {encoded['input_ids'].shape[1]} tokens")


if __name__ == "__main__":
    main()
