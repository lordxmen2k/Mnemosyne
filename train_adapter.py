#!/usr/bin/env python3
"""
Train a real LoRA adapter from a consolidation corpus.

This is the production path. The projection adapter in pipeline.py is the
dependency-free stand-in; this one is a LoRA over a frozen base model, fitted
by gradient descent on the corpus the consolidation produced.

    pip install torch transformers peft accelerate
    python3 train_adapter.py --corpus adapters/corpus-xxxxxxxx.jsonl \
        --base-model Qwen/Qwen3-1.7B --out adapters/

    # inspect a corpus without installing anything
    python3 train_adapter.py --corpus adapters/corpus-xxxxxxxx.jsonl --inspect

Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys


def read_corpus(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def inspect(rows):
    kinds = {}
    chars = 0
    for r in rows:
        kinds[r.get("kind", "?")] = kinds.get(r.get("kind", "?"), 0) + 1
        chars += len(r["question"]) + len(r["answer"])
    print(f"examples      {len(rows)}")
    print(f"by kind       {kinds}")
    print(f"characters    {chars}")
    print(f"units touched {len({r['unit_id'] for r in rows})}")
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--out", default="adapters")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--inspect", action="store_true")
    args = p.parse_args()

    if not os.path.exists(args.corpus):
        raise SystemExit(f"no such corpus: {args.corpus}")
    rows = read_corpus(args.corpus)
    if not rows:
        raise SystemExit(f"corpus is empty: {args.corpus}")
    inspect(rows)
    if args.inspect:
        return 0

    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  DataCollatorForSeq2Seq)
    except ImportError as exc:
        raise SystemExit(
            "training needs torch, transformers and peft: pip install torch transformers peft accelerate\n"
            f"(import failed: {exc})")

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    peft_cfg = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    # Train on the answer only: the question is the prompt, the answer is the
    # completion, and the prompt tokens are masked out of the loss.
    def encode(row):
        prompt = tok(row["question"], add_special_tokens=False)["input_ids"]
        answer = tok(row["answer"], add_special_tokens=False)["input_ids"]
        ids = (prompt + answer)[: args.max_length]
        labels = ([-100] * len(prompt) + answer)[: args.max_length]
        return {"input_ids": ids, "labels": labels}

    encoded = [encode(r) for r in rows]
    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)

    from torch.utils.data import DataLoader
    loader = DataLoader(encoded, batch_size=args.batch_size, shuffle=True, collate_fn=collator)

    steps = max(1, int(len(loader) * args.epochs))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    model.train()
    step = 0
    for epoch in range(math.ceil(args.epochs)):
        for batch in loader:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                print(f"  step {step}/{steps}  loss {loss.item():.4f}")
            if step >= steps:
                break
        if step >= steps:
            break

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"adapter written to {args.out}")
    print("serve it by merging it into the base, or by loading it in a serving")
    print("stack that supports LoRA adapters (vLLM, llama.cpp --lora).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
