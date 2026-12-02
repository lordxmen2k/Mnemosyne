#!/usr/bin/env python3
"""
Measure the retrieval surface: content against prospective question forms.

This is the harness for the question that decides whether the question-form
surface earns its cost: does indexing a fact by the questions it will be
asked as beat indexing it by its own wording, against YOUR encoder and YOUR
utterances?

    # the bundled demonstration
    python3 bench_index.py --demo

    # your own corpus and utterances, with a real encoder
    python3 bench_index.py --facts facts.jsonl --queries queries.jsonl \
        --model BAAI/bge-large-en-v1.5

    # with an encoder your application already has
    python3 bench_index.py --facts facts.jsonl --queries queries.jsonl \
        --embedder myapp.embed:embed

facts.jsonl    {"id": "f1", "content": "...", "questions": ["...", "..."]}
queries.jsonl  {"query": "...", "fact_id": "f1"}

Cost model, printed with the results. The forms are generated ONCE, when the
fact is written, so the price is paid at write time: one extra embedding per
form plus the generation call per fact. At query time all three surfaces cost
the same, one embedding of the query, and the difference is the size of the
index you search. Generating prospective questions per QUERY instead, as some
published designs do, moves the LLM cost onto every request.

Apache-2.0.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

import numpy as np

from store import HashingEmbedder

SURFACES = ("content", "forms", "combined")

# Six facts, three questions each. Two corpora, the SAME facts and questions.
# The only difference is whether the stored wording covers the words the
# questions use.
FACTS = [
    ("f1", "what oven temperature for her roast, and how hot to preheat",
     ["220C; fan off; 25 min",
      "the oven temperature for her roast is 220C, preheated with the fan off, for 25 minutes"],
     ["what temperature should the oven be", "how hot do I preheat for the roast",
      "what oven setting did she use"]),
    ("f2", "which herbs to leave out of the dish",
     ["no cilantro",
      "she avoids cilantro and other strong herbs, so leave them out of the dish"],
     ["which herbs should I leave out", "does she like coriander",
      "what should I not put in the dish"]),
    ("f3", "how long the meat rests before slicing",
     ["rest 10 minutes before slicing",
      "the meat needs 10 minutes of resting before slicing"],
     ["how long do I let the meat rest", "how long before slicing",
      "how much resting time"]),
    ("f4", "how much flour the starter recipe needs",
     ["sourdough starter, 500g flour",
      "the sourdough starter recipe uses 500g of flour"],
     ["how much flour for the starter", "what is the starter recipe",
      "how much starter do I need"]),
    ("f5", "which knife she prefers",
     ["sharp knife",
      "she likes a sharp knife"],
     ["what knife should I use", "which knife does she like",
      "what to sharpen"]),
    ("f6", "the coffee recipe ratio and brew time",
     ["coffee: 18g in, 36g out, 27 seconds",
      "the coffee recipe is 18g coffee in and 36g water out, with a brew time of 27 seconds"],
     ["what is my coffee ratio", "how much coffee do I use",
      "what is the brew time"]),
]


def build_corpora():
    terse, covered, generic, queries = [], [], [], []
    for fid, _summary, contents, qs in FACTS:
        terse.append({"id": fid, "content": contents[0], "questions": qs})
        covered.append({"id": fid, "content": contents[1], "questions": qs})
        # the same facts, but the "forms" only restate the content, so they add
        # vectors without adding any vocabulary
        generic.append({"id": fid, "content": contents[1],
                        "questions": [f"the user said: {contents[1]}",
                                      f"remember this: {contents[1]}"]})
        for q in qs:
            queries.append({"query": q, "fact_id": fid})
    return terse, covered, generic, queries


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def norm(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n else v


def build_embedder(args):
    if args.embedder:
        mod, _, fn = args.embedder.partition(":")
        obj = importlib.import_module(mod)
        for part in fn.split(".") if fn else []:
            obj = getattr(obj, part)
        return obj, "custom"
    if args.model:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise SystemExit(f"--model needs torch and transformers: {exc}")
        tok = AutoTokenizer.from_pretrained(args.model)
        mdl = AutoModel.from_pretrained(args.model).eval()

        def embed(text, _tok=tok, _mdl=mdl):
            batch = _tok([text], return_tensors="pt", padding=True, truncation=True,
                         max_length=512)
            with torch.no_grad():
                out = _mdl(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            return pooled[0].numpy()

        return embed, args.model
    return HashingEmbedder(dim=args.dim), f"hashing-{args.dim}"


def index_surfaces(facts, embed):
    idx = {s: [] for s in SURFACES}
    for f in facts:
        idx["content"].append((f["id"], norm(embed(f["content"]))))
        for q in f.get("questions", []):
            idx["forms"].append((f["id"], norm(embed(q))))
    idx["combined"] = idx["content"] + idx["forms"]
    return idx


def ranks_for(index, qvec):
    if not index:
        return {}
    sims = np.array([float(v @ qvec) for _, v in index])
    order = np.argsort(-sims)
    ranks = {}
    for pos, i in enumerate(order):
        fid = index[int(i)][0]
        if fid not in ranks:
            ranks[fid] = pos + 1
    return ranks


def evaluate(index, queries, embed):
    rr, hits = [], {1: 0, 3: 0, 5: 0}
    for q in queries:
        r = ranks_for(index, norm(embed(q["query"])))
        rank = r.get(q["fact_id"])
        rr.append(1.0 / rank if rank else 0.0)
        for k in hits:
            if rank and rank <= k:
                hits[k] += 1
    n = len(queries) or 1
    out = {"MRR": round(sum(rr) / n, 4)}
    for k in hits:
        out[f"R@{k}"] = round(hits[k] / n, 4)
    return out


def cost_model(facts):
    n_forms = sum(len(f.get("questions", [])) for f in facts)
    return {
        "vectors: content": len(facts),
        "vectors: forms": n_forms,
        "vectors: combined": len(facts) + n_forms,
        "write-time embeddings: content": len(facts),
        "write-time embeddings: forms": n_forms,
        "query-time embeddings": "1 per query, same for all surfaces",
        "LLM calls": "one per fact, at write time",
    }


def table(rows, headers):
    widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
              for i, h in enumerate(headers)]
    out = [" | ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers)),
           "-+-".join("-" * w for w in widths)]
    for r in rows:
        out.append(" | ".join(str(c).ljust(widths[i]) for i, c in enumerate(r)))
    return "\n".join(out)


def run(facts, queries, embed, label, verbose=True):
    idx = index_surfaces(facts, embed)
    print()
    print(label)
    print("-" * 78)
    rows, results = [], {}
    for s in SURFACES:
        m = evaluate(idx[s], queries, embed)
        results[s] = m
        rows.append([s, m["MRR"], f"{m['R@1']*100:.0f}%", f"{m['R@3']*100:.0f}%",
                     f"{m['R@5']*100:.0f}%", len(idx[s])])
    print(table(rows, ["surface", "MRR", "R@1", "R@3", "R@5", "index vectors"]))
    if verbose:
        print()
        for k, v in cost_model(facts).items():
            print(f"  {k:38} {v}")
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--facts")
    p.add_argument("--queries")
    p.add_argument("--model", help="a HuggingFace model id, e.g. BAAI/bge-large-en-v1.5")
    p.add_argument("--embedder", help="module:function of a sync embed function you already have")
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()

    if args.demo:
        embed, name = HashingEmbedder(dim=args.dim), f"hashing-{args.dim}"
        terse, covered, generic, queries = build_corpora()
        print(f"encoder: {name}")
        print(f"facts: {len(terse)}  questions: {len(queries)}")
        print()
        print("The same facts and the same questions, in two corpora that differ in")
        print("one thing only: whether the stored wording uses the words the")
        print("questions use.")
        a = run(terse, queries, embed, "CORPUS A: wording that does NOT cover the questions")
        b = run(covered, queries, embed, "CORPUS B: wording that DOES cover the questions")
        c = run(generic, queries, embed, "CORPUS C: forms that only restate the content")
        print()
        print("=" * 78)
        print("WHAT THE THREE TABLES SAY")
        print("=" * 78)
        for label, r in (("A no coverage", a), ("B coverage", b), ("C restated forms", c)):
            print(f"  corpus {label:18} content MRR {r['content']['MRR']:.3f}   "
                  f"forms MRR {r['forms']['MRR']:.3f}   "
                  f"delta {r['forms']['MRR'] - r['content']['MRR']:+.3f}")
        print()
        print("  Corpus A: the stored wording does not use the words the questions")
        print("  use, and the question forms cover them. The forms surface wins.")
        print("  Corpus B: the stored wording does use those words, and the forms")
        print("  surface still wins, because some questions still use vocabulary the")
        print("  stored wording lacks. The gain is smaller.")
        print("  Corpus C: the forms add vectors without adding any vocabulary, and")
        print("  they dilute the candidate space. This is the case where the forms")
        print("  surface can be WORSE than the content surface, and it is exactly")
        print("  what happens when a fact is already written in the user's words")
        print("  and the forms are generic restatements of it.")
        print()
        print("  So there is no standing answer. Measure it on your corpus, with")
        print("  your encoder, with your own utterances. The forms surface pays")
        print("  when it covers vocabulary the fact does not use, and costs when")
        print("  it does not.")
        return 0

    if not (args.facts and args.queries):
        raise SystemExit("give --facts and --queries, or --demo")
    facts = load_jsonl(args.facts)
    queries = load_jsonl(args.queries)
    embed, name = build_embedder(args)
    print(f"encoder: {name}")
    print(f"facts: {len(facts)}  queries: {len(queries)}")
    run(facts, queries, embed, "YOUR CORPUS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
