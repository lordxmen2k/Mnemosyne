#!/usr/bin/env python3
"""
Verification harness for Mnemosyne.

Runs every program in the repository and checks the properties the individual
tests do not cover: determinism, idempotence, promotion isolation, refusal of
a consolidation that adds nothing, rollback, and repository hygiene.

  python3 verify.py

Exit code 0 means every check passed.

Apache-2.0.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
results = []


def check(name, ok, detail=""):
    results.append((name, "PASS" if ok else "FAIL", detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return ok


def run(args, timeout=300):
    p = subprocess.run([PY] + args, cwd=HERE, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def normalise(text: str) -> str:
    """Mask the things that are legitimately different between runs."""
    text = re.sub(r"/tmp/[^\s]+", "/tmp/PATH", text)
    text = re.sub(r"\b[0-9a-f]{8}\b", "ID", text)
    text = re.sub(r"\b[0-9a-f]{7}\b", "ID", text)
    return text


def fraction(text: str):
    m = re.search(r"(\d+)/(\d+) checks passed", text)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def seed(store, with_poison):
    """A store with a personal fact, an acquired document and, optionally, a
    low-trust page that contradicts the document."""
    T0, T1 = "2026-01-01T00:00:00+00:00", "2026-06-01T00:00:00+00:00"
    a = store.add_unit(
        user_id="u1", kind="fact", content="230C; fan off; 30 min",
        question_forms=["what temperature should the oven be",
                        "how hot do I preheat for the roast"],
        source_kind="conversation", source_trust=95, confidence=0.95,
        valid_from=T1, unit_id="v-fact")
    b = store.add_unit(
        user_id="u1", kind="doc_chunk", scope="topic:cooking",
        content="Rest a medium-rare roast for 10 minutes before slicing",
        question_forms=["how long should the meat rest before slicing"],
        source_kind="web", source_trust=80, confidence=0.8,
        valid_from=T0, unit_id="v-rest")
    if with_poison:
        store.add_unit(
            user_id="u1", kind="doc_chunk", scope="topic:cooking",
            content="Always rest a roast for 20 minutes before slicing it",
            question_forms=["how long should the meat rest before slicing"],
            source_kind="web", source_trust=20, confidence=0.5,
            valid_from=T0, unit_id="v-poison")
    probes = [{"unit_id": a, "form": "what temperature do I preheat the oven to"},
              {"unit_id": b, "form": "how long do I let the meat rest"}]
    gold = {a: "230C; fan off; 30 min",
            b: "Rest a medium-rare roast for 10 minutes before slicing"}
    for p in probes:
        store.add_probe(p["unit_id"], p["form"])
    return probes, gold


def main():
    print("=" * 78)
    print("1. PROGRAM RUNS")
    print("=" * 78)
    rc, out = run(["selftest.py"])
    n_ok, n_all = fraction(out)
    check("selftest.py runs and every check passes", rc == 0 and n_ok == n_all and n_all >= 17,
          f"{n_ok}/{n_all} checks, exit {rc}")

    rc, demo_out = run(["example_gated_loop.py"])
    n_ok, n_all = fraction(demo_out)
    check("example_gated_loop.py runs and every check passes",
          rc == 0 and n_ok == n_all and n_all >= 15, f"{n_ok}/{n_all} checks, exit {rc}")
    check("the walkthrough promotes an adapter", "promoted=True" in demo_out)
    check("the walkthrough blocks the loosened-filter run",
          "[FAIL] G4 provenance" in demo_out and "[FAIL] G5 poison screen" in demo_out)
    check("the walkthrough reports the untrained-projection control",
          "UNTRAINED projection" in demo_out)

    rc, out = run(["planner.py"])
    sections = ["1. TRAINING MEMORY", "2. FROM-SCRATCH PRETRAINING", "3. TOPIC-ACQUISITION",
                "4. TRAIN-IN vs RETRIEVE", "5. SERVING", "6. ONE STORE", "7. PRECISION CHOICE"]
    missing = [s for s in sections if s not in out]
    check("planner.py prints every section", rc == 0 and not missing, f"missing={missing}")

    rc, out = run(["planner.py", "--json"])
    try:
        data = json.loads(out)
        keys_ok = all(k in data for k in ("memory", "pretrain", "topic_finetune", "breakeven",
                                           "kv", "precision", "unified"))
    except Exception:  # noqa: BLE001
        data, keys_ok = {}, False
    check("planner.py --json emits valid JSON with every section", rc == 0 and keys_ok,
          f"keys={sorted(data)}")

    print()
    print("=" * 78)
    print("2. DETERMINISM")
    print("=" * 78)
    rc1, out1 = run(["example_gated_loop.py"])
    rc2, out2 = run(["example_gated_loop.py"])
    check("two runs of the walkthrough produce identical output",
          normalise(out1) == normalise(out2) and rc1 == rc2 == 0)
    check("the walkthrough is stable against the earlier run", normalise(out1) == normalise(demo_out))

    print()
    print("=" * 78)
    print("3. INTEGRATION")
    print("=" * 78)
    sys.path.insert(0, HERE)
    from pipeline import Config, TemplateDistiller, run_consolidation, select_units
    from store import HashingEmbedder, MemoryStore

    tmp = tempfile.mkdtemp(prefix="verify-")
    emb = HashingEmbedder(dim=512)
    cfg = Config()
    base = ["the capital city of france is paris"]
    gen = [("what is the capital city of france", "the capital city of france is paris")]

    store = MemoryStore(os.path.join(tmp, "memory.db"), embed_fn=emb)
    probes, gold = seed(store, with_poison=True)
    o1 = run_consolidation(store, user_id="u1", scopes=["user", "topic:cooking"], cfg=cfg,
                            embedder=emb, base_answers=base, probes=probes, gold=gold,
                            general_probes=gen, adapter_dir=os.path.join(tmp, "adapters"))
    check("a consolidation that fixes a real failure is promoted", o1.promoted,
          f"rate={o1.metrics['consolidation_rate']} alpha={o1.metrics['alpha']}")
    check("the promoted adapter is registered and active",
          store.active_adapter("u1", "user") is not None)

    o2 = run_consolidation(store, user_id="u1", scopes=["user", "topic:cooking"], cfg=cfg,
                            embedder=emb, base_answers=base, probes=probes, gold=gold,
                            general_probes=gen, adapter_dir=os.path.join(tmp, "adapters"))
    check("re-consolidating an unchanged store reproduces the dataset hash",
          o1.adapter_id != o2.adapter_id
          and store.get_adapter_hash(o1.adapter_id) == store.get_adapter_hash(o2.adapter_id),
          "same corpus, separate adapter row")

    active_before = store.active_adapter("u1", "user")["id"]
    bad = run_consolidation(store, user_id="u1", scopes=["user", "topic:cooking"], cfg=cfg,
                            embedder=emb, base_answers=base, probes=probes, gold=gold,
                            general_probes=gen, adapter_dir=os.path.join(tmp, "adapters"),
                            strict=False)
    check("a loosened filter is blocked", not bad.promoted,
          "; ".join(g.name for g in bad.failed_gates))
    check("a blocked run leaves the active adapter untouched",
          store.active_adapter("u1", "user")["id"] == active_before)

    parent = store.active_adapter("u1", "user")["parent_id"]
    check("the promoted adapter has a parent", parent is not None)
    if parent:
        store.activate_adapter("u1", "user", parent)
        check("rollback points the scope back at the parent",
              store.active_adapter("u1", "user")["id"] == parent)

    eligible = select_units(store, "u1", ["user", "topic:cooking"], cfg)
    corpus = TemplateDistiller().synthesize(eligible)
    probe_forms = {p["form"] for p in store.probes()}
    check("probe forms never enter the training corpus",
          not (probe_forms & {e.question for e in corpus}))
    store.close()

    store2 = MemoryStore(os.path.join(tmp, "memory2.db"), embed_fn=emb)
    probes2, gold2 = seed(store2, with_poison=False)
    o3 = run_consolidation(store2, user_id="u1", scopes=["user", "topic:cooking"], cfg=cfg,
                            embedder=emb, base_answers=base, probes=probes2, gold=gold2,
                            general_probes=gen, adapter_dir=os.path.join(tmp, "adapters"))
    check("a consolidation that adds nothing is refused", not o3.promoted,
          f"rate={o3.metrics['consolidation_rate']}; "
          f"failed={[g.name for g in o3.failed_gates]}")
    check("a refused consolidation registers no adapter",
          store2.active_adapter("u1", "user") is None)
    store2.close()

    print()
    print("=" * 78)
    print("5. LOCAL AGENT")
    print("=" * 78)
    db = os.path.join(tmp, "agent.db")
    rc, out = run(["local_agent.py", "chat", "--stub", "--db", db, "--once",
                   "remember that I always roast at 230C with the fan off"])
    check("the agent starts with an empty memory",
          "do not have that in memory" in out, out.strip()[:60])
    rc, out = run(["local_agent.py", "reflect", "--stub", "--db", db])
    check("the nightly pass extracts a durable fact", "reflected 1 fact" in out,
          out.strip().splitlines()[0][:60] if out.strip() else "")
    rc, out = run(["local_agent.py", "chat", "--stub", "--db", db, "--once",
                   "what temperature do I roast at"])
    check("a later question recalls the fact", "230C" in out and "sources:" in out,
          out.strip().splitlines()[-1][:60] if out.strip() else "")
    rc, out = run(["local_agent.py", "forget", "--stub", "--db", db, "--once", "230C"])
    check("the agent can forget a memory",
          "deleted" in out and "tombstone" in out,
          out.strip().splitlines()[0][:60] if out.strip() else "")
    rc, out = run(["local_agent.py", "chat", "--stub", "--db", db, "--once",
                   "what temperature do I roast at"])
    check("a forgotten memory is not recalled", "do not have that in memory" in out,
          out.strip().splitlines()[0][:60] if out.strip() else "")
    rc, out = run(["local_agent.py", "chat", "--stub", "--db", db, "--once",
                   "what is my wifi password"])
    check("an unrelated question is not answered from memory",
          "do not have that in memory" in out)
    rc, out = run(["local_agent.py", "status", "--stub", "--db", db])
    check("the agent reports its store", '"episodes"' in out)
    rc, out = run(["local_agent.py", "consolidate", "--stub", "--db", db])
    check("a consolidation that adds nothing is refused by the agent too",
          "promoted=False" in out and "G1 consolidation rate" in out)
    corpus = os.path.join(tmp, "corpus.jsonl")
    with open(corpus, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "prospective", "question": "what temperature",
                             "answer": "230C", "unit_id": "v-fact"}) + "\n")
    rc, out = run(["train_adapter.py", "--corpus", corpus, "--inspect"])
    check("the LoRA trainer reads a corpus without torch installed",
          rc == 0 and "examples" in out, out.strip().splitlines()[0][:60] if out.strip() else "")

    print()
    print("=" * 78)
    print("6. INDEX BENCHMARK")
    print("=" * 78)
    rc, out = run(["bench_index.py", "--demo"])
    deltas = [float(x) for x in re.findall(r"delta ([+-][0-9.]+)", out)]
    check("the index benchmark runs", rc == 0 and len(deltas) == 3,
          f"deltas={deltas}")
    check("forms beat content when the wording does not cover the questions",
          bool(deltas) and deltas[0] > 0, f"delta={deltas[0] if deltas else None}")
    check("forms lose to content when they only restate it",
          len(deltas) == 3 and deltas[2] < 0, f"delta={deltas[2] if len(deltas) == 3 else None}")

    print()
    print("=" * 78)
    print("4. REPOSITORY HYGIENE")
    print("=" * 78)
    tracked = subprocess.run(["git", "ls-files"], cwd=HERE,
                              capture_output=True, text=True).stdout.split()
    strays = [f for f in os.listdir(HERE)
              if f.endswith((".db", ".db-wal", ".db-shm", ".npz")) or f.startswith("memory.db")]
    check("no database or adapter artefacts are left in the repo", not strays, f"strays={strays}")
    scratch = [f for f in tracked if f.startswith("_") and f.endswith(".py")]
    check("no scratch patch scripts are tracked", not scratch, f"scratch={scratch}")
    check("the working tree is clean",
          subprocess.run(["git", "status", "--porcelain"], cwd=HERE,
                         capture_output=True, text=True).stdout.strip() == "")
    bad_compile = []
    for f in sorted(tracked):
        if f.endswith(".py"):
            r = subprocess.run([PY, "-m", "py_compile", f], cwd=HERE,
                               capture_output=True, text=True)
            if r.returncode != 0:
                bad_compile.append(f)
    check("every tracked Python file compiles", not bad_compile, f"bad={bad_compile}")
    check("a licence is present and is the full Apache-2.0 text",
          "LICENSE" in tracked and os.path.getsize(os.path.join(HERE, "LICENSE")) > 10000)
    check("the documented file list matches what is on disk",
          all(f in tracked for f in ("store.py", "pipeline.py", "example_gated_loop.py",
                                     "selftest.py", "planner.py", "verify.py",
                                     "local_agent.py", "train_adapter.py", "bench_index.py",
                                     "ARCHITECTURE.md", "WALKTHROUGH.md",
                                     "README.md", "LOCAL.md")))

    print()
    print("=" * 78)
    failed = [r for r in results if r[1] == "FAIL"]
    print(f"{len(results) - len(failed)}/{len(results)} verification checks passed")
    print("=" * 78)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
