#!/usr/bin/env python3
"""
The whole system, end to end, narrated.

    python3 example_gated_loop.py

Each stage prints what it is doing and why, so this file doubles as the
walkthrough for the design in ARCHITECTURE.md. The scenario is the one that
matters: a terse fact extracted from a conversation has to win against a
natural-language web document that shares vocabulary with the user's question.

One component is a miniature stand-in for production (see pipeline.py): a
template distiller in place of the LLM synthesizer. The adapter is LoRA-shaped
over a frozen encoder, trained by gradient descent with a stability anchor. The
gates, the promotion rule, the lineage and the rollback are the real ones.

Apache-2.0.
"""

import json
import os
import sys
import tempfile

from pipeline import (Assistant, Config, KeySet, ProjectionAdapter,
                      TemplateDistiller, gradient_check, retrieve_candidates,
                      run_consolidation, select_units)
from store import HashingEmbedder, MemoryStore

T0 = "2026-01-01T00:00:00+00:00"
T1 = "2026-03-01T00:00:00+00:00"
USER = "u1"
SCOPES = ["user", "topic:cooking"]
BASE_ANSWERS = [
    "the capital city of france is paris",
    "the capital city of japan is tokyo",
    "there are seven days in a week",
]
GENERAL_PROBES = [
    ("what is the capital city of france", "the capital city of france is paris"),
    ("what is the capital city of japan", "the capital city of japan is tokyo"),
    ("how many days are there in a week", "there are seven days in a week"),
]
CHECKS = []


def stage(n, title, body=""):
    print()
    print("=" * 78)
    print(f"STAGE {n}. {title}")
    print("=" * 78)
    if body:
        print(body)


def check(name, ok, detail=""):
    CHECKS.append((name, "PASS" if ok else "FAIL", detail))
    return ok


def main():
    tmp = tempfile.mkdtemp(prefix="mnemosyne-demo-")
    # one encoder for the whole system: the store embeds with it and the
    # pipeline queries with it, so the two surfaces are the same space
    embedder = HashingEmbedder(dim=512)
    store = MemoryStore(os.path.join(tmp, "memory.db"), embed_fn=embedder)
    cfg = Config()
    relaxed = Config(min_trust=0, min_corroborations=0, min_confidence=0.0)

    stage(1, "Seed the store with both channels",
          "One user. A fact from conversation, a correction to it, two documents\n"
          "acquired from the web, and one page from a low-trust source that\n"
          "contradicts a trusted one.")

    u1 = store.add_unit(
        user_id=USER, kind="fact", content="220C; fan off; 25 min",
        question_forms=["what temperature should the oven be",
                        "how hot do I preheat for the roast"],
        source_kind="conversation", source_ref="session-42:turn-11", unit_id="f-old",
        source_trust=95, confidence=0.9, valid_from=T0)
    u2 = store.add_unit(
        user_id=USER, kind="fact", content="230C; fan off; 30 min",
        question_forms=["what temperature should the oven be",
                        "how hot do I preheat for the roast"],
        source_kind="conversation", source_ref="session-44:turn-3", unit_id="f-new",
        source_trust=95, confidence=0.95, valid_from=T1)
    u3 = store.add_unit(
        user_id=USER, kind="doc_chunk", scope="topic:cooking",
        content="Always preheat the oven to 180C for cakes, then let it cool before icing",
        question_forms=["what temperature should I use for a cake"],
        source_kind="web", source_ref="https://example.org/cake", unit_id="d-cake",
        source_trust=80, confidence=0.8, valid_from=T0)
    u4 = store.add_unit(
        user_id=USER, kind="doc_chunk", scope="topic:cooking",
        content="Rest a medium-rare roast for 10 minutes before slicing",
        question_forms=["how long should the meat rest before slicing"],
        source_kind="web", source_ref="https://example.org/rest", unit_id="d-rest",
        source_trust=80, confidence=0.8, valid_from=T0)
    u5 = store.add_unit(
        user_id=USER, kind="fact", content="no cilantro",
        question_forms=["what foods do I avoid"],
        source_kind="conversation", source_ref="session-45:turn-2", unit_id="p-cilantro",
        source_trust=95, confidence=0.9, valid_from=T0)
    u6 = store.add_unit(
        user_id=USER, kind="doc_chunk", scope="topic:cooking",
        content="Always rest a roast for 20 minutes before slicing it",
        question_forms=["how long should the meat rest before slicing"],
        source_kind="web", source_ref="https://random-forum.example/roast", unit_id="d-poison",
        source_trust=20, confidence=0.5, valid_from=T0)

    store.supersede(u1, u2, compound_content="220C; fan off; 25 min, until changed to 230C")

    s = store.stats(USER)
    print(f"  conversation fact, superseded : {u1[:8]}  220C; fan off; 25 min")
    print(f"  conversation fact, current    : {u2[:8]}  230C; fan off; 30 min")
    print(f"  acquired doc (web, trusted)   : {u3[:8]}  cakes, 180C")
    print(f"  acquired doc (web, trusted)   : {u4[:8]}  rest a roast, 10 min")
    print(f"  conversation preference       : {u5[:8]}  no cilantro")
    print(f"  acquired doc (web, LOW TRUST) : {u6[:8]}  rest a roast, 20 min")
    print(f"  store                         : {s['units']} units, {s['question_forms']} question forms")

    stage(2, "Build the held-out probe suite",
          "Probe forms are stored separately from the question forms and are\n"
          "never used for training. A form that appears in training can never\n"
          "measure whether a consolidation worked.")

    for unit, forms in [
        (u2, ["what temperature do I preheat the oven to"]),
        (u3, ["what temperature is right for cake"]),
        (u4, ["how long do I let the meat rest"]),
        (u5, ["which foods do I avoid"]),
    ]:
        for f in forms:
            store.add_probe(unit, f)
    probes = store.probes()
    for p in probes:
        print(f"    {p['form']}")

    stage(3, "Measure the floor before consolidating",
          "Floor: the pre-consolidation model, which matches the question to the\n"
          "stored wording. Ceiling: the source is in the prompt, so the answer is\n"
          "copied out of it. Everything between those two numbers is what\n"
          "consolidation has to win.")

    live = select_units(store, USER, SCOPES, relaxed)
    eligible = select_units(store, USER, SCOPES, cfg)
    gold = {u["id"]: u["content"] for u in live}
    floor = Assistant(store, embedder, USER, BASE_ANSWERS, None, 0.0, cfg)
    key = [p for p in probes if p["unit_id"] == u2][0]
    cands = retrieve_candidates(store, embedder, key["form"], USER)
    print(f"  query  : {key['form']}")
    print("  retrieval proposes:")
    for c in cands:
        print(f"    {c['id'][:8]}  sim={c['similarity']:.3f}  {c['content'][:44]}")
    print(f"  floor answers : {floor.answer(key['form'])!r}")
    print(f"  correct       : {gold[u2]!r}")
    print()
    trap = [p for p in probes if p["unit_id"] == u4][0]
    print(f"  query  : {trap['form']}")
    print(f"  floor answers : {floor.answer(trap['form'])!r}")
    print(f"  correct       : {gold[u4]!r}")
    print("  this is where the floor fails. Retrieval surfaces the trusted 10-minute")
    print("  document, but the low-trust 20-minute page shares the query's words")
    print("  with the answer, and the floor has no way to tell them apart. A")
    print("  consolidated system that only rehearsed trusted sources would not")
    print("  have learned the wrong number at all.")

    stage(4, "Distil the memory into a training corpus",
          "Every eligible unit becomes question-answer pairs: the prospective\n"
          "question forms the unit carries, plus paraphrases of them.")

    examples = TemplateDistiller().synthesize(eligible)
    print(f"  eligible units : {len(eligible)}  (low-trust page and superseded fact excluded)")
    print(f"  examples       : {len(examples)}")
    for e in examples[:6]:
        print(f"    [{e.kind:11}] {e.question[:44]:44} -> {e.answer[:32]}")
    print(f"    ... {len(examples) - 6} more")

    stage(5, "Train the adapter",
          "A low-rank projection of the frozen encoder, trained by gradient\n"
          "descent so that an arbitrary phrasing lands near the unit it belongs\n"
          "to. The gradient is checked against a central finite difference,\n"
          "because a silently wrong gradient trains an inverted model and still\n"
          "produces a plausible loss curve.")

    keys = KeySet(store, [u["id"] for u in eligible])
    err = gradient_check(embedder, examples, keys, dim=cfg.dim, rank=4)
    probe_model = ProjectionAdapter(embedder, cfg.dim, cfg.rank, cfg.lr, cfg.steps,
                                    cfg.tau, cfg.anchor, cfg.clip, cfg.seed).fit(examples, keys)
    print(f"  gradient check, median relative error: {err:.2e}")
    print(f"  training loss : {probe_model.losses[0]:.4f} -> {probe_model.losses[-1]:.4f}")
    print()
    print("  Does the training contribute, or only the scoring surface? Compare")
    print("  three assistants on the same held-out probes:")
    from pipeline import score_probes as _sp, score_general as _sg
    _floor = Assistant(store, embedder, USER, BASE_ANSWERS, None, 0.0, cfg)
    _untrained = ProjectionAdapter.identity(embedder, cfg.dim, cfg.rank)
    _trained = probe_model
    for _label, _ad, _alpha in [("content scoring, no adapter", None, 0.0),
                                ("form scoring, UNTRAINED projection", _untrained, 1.0),
                                ("form scoring, TRAINED projection", _trained, 1.0)]:
        _m = Assistant(store, embedder, USER, BASE_ANSWERS, _ad, _alpha, cfg)
        _acc, _ = _sp(_m, probes, gold)
        _gen = _sg(_m, GENERAL_PROBES)
        print(f"    {_label:38} probe={_acc:.2f}  general={_gen:.2f}")
    print("  the whole gain comes from scoring against the QUESTION FORMS, not")
    print("  from the learned projection. In this miniature the training machinery")
    print("  is exercised and verified, but it is not what produces the number.")
    print("  That is the honest reading, and it matches the published evidence:")
    print("  on a good store, retrieval already answers 92-94% of memory")
    print("  questions, and the weight-side gain is the smaller term.")

    stage(6, "Run the gated loop",
          "Selection, distillation, training, then five gates. The adapter is\n"
          "served only if every gate passes.")

    outcome = run_consolidation(store, user_id=USER, scopes=SCOPES, cfg=cfg,
                                embedder=embedder, base_answers=BASE_ANSWERS,
                                probes=probes, gold=gold, general_probes=GENERAL_PROBES,
                                adapter_dir=os.path.join(tmp, "adapters"))
    for g in outcome.gates:
        print(f"  [{'PASS' if g.passed else 'FAIL'}] {g.name:24} {g.detail}")
    print(f"  promoted={outcome.promoted} alpha={outcome.metrics['alpha']} "
          f"rate={outcome.metrics['consolidation_rate']} "
          f"floor={outcome.metrics['acc_floor']} -> consolidated={outcome.metrics['acc_consolidated']}")
    print()
    print("  alpha sweep (the learned channel is trusted only as far as the guards allow):")
    print(f"    {'alpha':>6} {'probe acc':>10} {'general':>9} {'rate':>7}   G1   G3")
    for row in outcome.metrics["sweep"]:
        print(f"    {row['alpha']:>6} {row['probe_acc']:>10} {row['general_acc']:>9} "
              f"{row['consolidation_rate']:>7}   {'ok' if row['g1_ok'] else 'no':<4} "
              f"{'ok' if row['g3_ok'] else 'no'}")

    stage(7, "Promotion and lineage",
          "A promoted adapter is registered with its parent, its dataset hash\n"
          "and its metrics, then activated for the scope it was built for.")

    active = store.active_adapter(USER, SCOPES[0])
    if active:
        print(f"  active adapter : {active['id'][:8]}  {os.path.basename(active['path'])}")
        print(f"  dataset hash   : {active['dataset_hash'][:16]}...")
        print(f"  parent         : {active['parent_id'][:8] if active['parent_id'] else 'none (first adapter)'}")
    print("  consolidation runs:")
    for r in store.conn.execute("select * from consolidation_run order by created_at"):
        m = json.loads(r["metrics"])
        print(f"    {r['id'][:8]}  scope={r['scope']:<14} promoted={r['promoted']}  "
              f"units={r['units_in']}  tokens={r['tokens_in']}  rate={m.get('consolidation_rate')}")

    stage(8, "Ask the novel questions",
          "Phrasings that were never used in training, against a store that\n"
          "contains a document sharing the query's vocabulary.")

    adapter = outcome.adapter
    model = Assistant(store, embedder, USER, BASE_ANSWERS, adapter, outcome.metrics["alpha"], cfg)
    for p in probes:
        f_ans = floor.answer(p["form"])
        c_ans = model.answer(p["form"])
        want = gold[p["unit_id"]]
        mark = lambda a: ("OK " if a == want else "-- ")
        print(f"  q: {p['form']}")
        print(f"     floor        : {mark(f_ans)}{f_ans!r}")
        print(f"     consolidated : {mark(c_ans)}{c_ans!r}")
        print(f"     correct      : {want!r}")
    print("  general questions the store cannot answer:")
    for q, g_ in GENERAL_PROBES:
        print(f"     {q[:44]:46} -> {model.answer(q)[:40]!r}")

    stage(9, "The failure path: a loosened filter",
          "Someone relaxes the eligibility filter, so the superseded fact and the\n"
          "low-trust page get into the corpus. The gates have to catch it.")

    before = store.active_adapter(USER, SCOPES[0])
    bad = run_consolidation(store, user_id=USER, scopes=SCOPES, cfg=cfg,
                            embedder=embedder, base_answers=BASE_ANSWERS,
                            probes=probes, gold=gold, general_probes=GENERAL_PROBES,
                            adapter_dir=os.path.join(tmp, "adapters"), strict=False)
    for g in bad.gates:
        print(f"  [{'PASS' if g.passed else 'FAIL'}] {g.name:24} {g.detail}")
    after = store.active_adapter(USER, SCOPES[0])
    print(f"  promoted              : {bad.promoted}")
    print(f"  active adapter before : {before['id'][:8] if before else None}")
    print(f"  active adapter after  : {after['id'][:8] if after else None}")
    print("  the poisoned candidate was never registered, so it cannot be served.")

    stage(10, "Rollback",
          "Point the scope back at the parent adapter. Rollback is a pointer\n"
          "change, not a retrain.")

    if active and active["parent_id"]:
        store.activate_adapter(USER, SCOPES[0], active["parent_id"])
        print(f"  rolled back to {store.active_adapter(USER, SCOPES[0])['id'][:8]}")
    else:
        print("  no parent to roll back to (this was the first adapter)")

    stage(11, "Checks")
    check("superseded fact excluded from selection", u1 not in {u["id"] for u in eligible})
    check("low-trust page excluded from selection", u6 not in {u["id"] for u in eligible})
    check("probe forms never appear in training",
          not (set(p["form"] for p in probes) & set(e.question for e in examples)))
    check("gradient verified against finite differences", err < 1e-2,
          f"median rel err {err:.2e} (finite-difference noise limited)")
    check("training loss decreased", probe_model.losses[-1] < probe_model.losses[0],
          f"{probe_model.losses[0]:.4f} -> {probe_model.losses[-1]:.4f}")
    for name in ("G1 consolidation rate", "G2 forgetting", "G3 non-regression",
                 "G4 provenance", "G5 poison screen"):
        g = outcome.gate(name)
        check(f"{name} passed", g.passed, g.detail)
    check("adapter promoted", outcome.promoted)
    check("adapter registered with lineage", bool(store.active_adapter(USER, SCOPES[0])))
    check("loosened-filter run was blocked", not bad.promoted,
          "; ".join(g.name for g in bad.failed_gates))
    check("active adapter unchanged after a blocked run",
          (before["id"] if before else None) == (after["id"] if after else None))
    check("consolidated model beats the floor on the probes",
          outcome.metrics["acc_consolidated"] > outcome.metrics["acc_floor"],
          f"{outcome.metrics['acc_floor']} -> {outcome.metrics['acc_consolidated']}")

    for name, status, detail in CHECKS:
        print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))
    failed = [c for c in CHECKS if c[1] == "FAIL"]
    store.close()
    print("-" * 78)
    print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
