# 12 GB self-updating LLM: feasibility planner

Calculator for the question "can one 12 GB GPU host a model that learns a new
topic by acquiring and training on it, and answers both that topic and
ordinary conversation from the same memory?"

    python3 planner.py
    python3 planner.py --tok-s 12000    # use your own measured throughput
    python3 planner.py --json

Everything printed is computed from the ASSUMPTIONS block at the top of
planner.py, which is echoed before the tables so any figure can be traced.

Throughput reference: LLMQ, arXiv:2512.15306, Table 1 (single RTX 5060 Ti
16GB, BF16 pretraining). The 12 GB row scales that by 0.7 because less
memory means more offload and recompute. Override with --tok-s after
measuring your own card.

Apache-2.0.
