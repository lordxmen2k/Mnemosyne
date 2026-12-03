#!/usr/bin/env python3
"""
End-to-end check of the memory store and the read path that ships.

Covers both channels (conversation and acquired topic knowledge), a
conversation correction, the bi-temporal validity filter, the question-form
retrieval surface, the keyword channel, and the integrity guards.

  python3 selftest.py
"""

import os
import sys
import tempfile

from pipeline import (Assistant, Config, misaligned_forms, retrieve_candidates,
                      select_units, unreachable_units)
from store import HashingEmbedder, MemoryStore, utcnow

PASS, FAIL = "PASS", "FAIL"
results = []

T0 = "2026-01-01T00:00:00+00:00"
T1 = "2026-06-01T00:00:00+00:00"
TMID = "2026-03-01T00:00:00+00:00"
USER = "u1"


def check(name, ok, detail=""):
    results.append((name, PASS if ok else FAIL, detail))
    return ok


def main():
    tmp = tempfile.mkdtemp(prefix="memstore-")
    path = os.path.join(tmp, "memory.db")
    emb = HashingEmbedder(dim=512)
    store = MemoryStore(path, embed_fn=emb)
    cfg = Config()

    # --- conversation channel ------------------------------------------------
    f1 = store.add_unit(
        user_id=USER, kind="fact", content="220C; fan off; 25 min",
        question_forms=["what temperature should the oven be",
                        "how hot do I preheat for the roast"],
        source_kind="conversation", source_ref="session-42:turn-11",
        source_trust=95, confidence=0.9, valid_from=T0)

    f2 = store.add_unit(
        user_id=USER, kind="fact", content="230C; fan off; 30 min",
        question_forms=["what temperature should the oven be",
                        "how hot do I preheat for the roast"],
        source_kind="conversation", source_ref="session-44:turn-3",
        source_trust=95, confidence=0.95, valid_from=T1)

    # --- acquired channel ----------------------------------------------------
    d1 = store.add_unit(
        user_id=USER, kind="doc_chunk", scope="topic:cooking",
        content="Rest a medium-rare roast for 10 minutes before slicing",
        question_forms=["how long should the meat rest before slicing"],
        source_kind="web", source_ref="https://example.org/rest",
        source_trust=80, confidence=0.8, valid_from=T0)

    # --- a unit that has no question forms: unreachable by construction -------
    orphan = store.add_unit(
        user_id=USER, kind="fact", content="the blue one",
        source_kind="conversation", source_trust=95, confidence=0.9, valid_from=T0)

    # --- another user's unit: must never leak ---------------------------------
    other = store.add_unit(
        user_id="u2", kind="fact", content="someone else's oven setting",
        question_forms=["what temperature should the oven be"],
        source_kind="conversation", source_trust=95, confidence=0.9, valid_from=T0)

    # --- the correction -------------------------------------------------------
    store.supersede(f1, f2, compound_content="220C; fan off; 25 min, until changed to 230C")

    q = "what temperature do I preheat the oven to"

    # 1. the question-form surface retrieves the terse fact
    cands = retrieve_candidates(store, emb, q, USER)
    got = [c["id"] for c in cands]
    check("question-form surface retrieves the terse fact", f2 in got, f"candidates={[c[:8] for c in got]}")

    # 2. another user's unit never appears
    check("another user's unit never appears", other not in got)

    # 3. the unit with no question forms is unreachable
    check("a unit with no question forms is unreachable", orphan not in got)
    s = store.stats(USER)
    check("stats() reports units with no question forms", s["units_without_forms"] == 1,
          f"units_without_forms={s['units_without_forms']}")

    # 4. the superseded fact is excluded from retrieval now
    check("superseded fact excluded from retrieval", f1 not in got)

    # 5. but it is still retrievable at a timestamp before the correction
    hist = retrieve_candidates(store, emb, q, USER, now=TMID)
    check("superseded fact retrievable before the correction",
          f1 in [c["id"] for c in hist])

    # 6. the old row is retained with a closed validity window
    old = store.get(f1)
    check("superseded row retained with a closed validity window",
          old is not None and old["valid_to"] == T1 and old["superseded_by"] == f2,
          f"valid_to={old['valid_to'] if old else None}")

    # 7. the keyword channel searches the QUESTION FORMS, not the content.
    #    A word that appears in a stored fact's wording but in none of its
    #    question forms ("medium") must not match, because content matching is
    #    what hands the answer to whichever document shares the query's
    #    vocabulary.
    bm = store.bm25_form_ranks("meat", USER)
    check("keyword channel ranks a unit by a form word", f2 in bm or d1 in bm,
          f"ranks={[k[:8] for k in bm]}")
    content_only = store.bm25_form_ranks("medium", USER)
    check("keyword channel ignores content-only words", not content_only,
          f"ranks={[k[:8] for k in content_only]}")

    # 8. probe forms live apart from question forms
    store.add_probe(f2, "what temperature do I preheat the oven to")
    forms = [r["form"] for r in store.forms(f2)]
    probes = [r["form"] for r in store.probes()]
    check("probe forms are stored apart from question forms",
          "what temperature do I preheat the oven to" not in forms
          and "what temperature do I preheat the oven to" in probes)

    # 9. hit counts are recorded per form
    store.hit_form(f2, "what temperature should the oven be")
    fs = store.forms(f2)
    check("question-form hit counts recorded", fs and fs[0]["hit_count"] >= 1,
          f"hit_count={fs[0]['hit_count'] if fs else None}")

    # 10. a backwards validity window is refused
    bad = store.add_unit(
        user_id=USER, kind="fact", content="older value",
        question_forms=["what temperature should the oven be"],
        source_kind="conversation", source_trust=95, confidence=0.9, valid_from=T0)
    raised = False
    try:
        store.supersede(f2, bad)
    except ValueError:
        raised = True
    check("supersede() refuses a backwards validity window", raised)

    # 11. double supersession is refused
    raised = False
    try:
        store.supersede(f1, f2)
    except ValueError:
        raised = True
    check("supersede() refuses double supersession", raised)

    # 12. a unit dated in the future is not live
    future = store.add_unit(
        user_id=USER, kind="fact", content="not yet true",
        question_forms=["what is true next month"],
        source_kind="conversation", source_trust=95, confidence=0.9,
        valid_from="2099-01-01T00:00:00+00:00")
    live = select_units(store, USER, ["user", "topic:cooking"], cfg)
    check("a future-dated unit is not live", future not in [u["id"] for u in live])

    # 13. a withdrawn unit is never served
    withdrawn = store.add_unit(
        user_id=USER, kind="fact", content="consent withdrawn",
        question_forms=["what did you say about consent"],
        source_kind="conversation", source_trust=95, confidence=0.9,
        consent_state="denied", valid_from=T0)
    w_cands = retrieve_candidates(store, emb, "what did you say about consent", USER)
    check("a unit without consent is never served",
          withdrawn not in [c["id"] for c in w_cands])

    # 13b. a form that is not about its fact is reported
    skewed = store.add_unit(
        user_id=USER, kind="fact", content="the user drinks oolong tea every morning",
        question_forms=["what did the user mention on that", "anything else on that"],
        source_kind="conversation", source_trust=95, confidence=0.9, valid_from=T0)
    bad_forms = misaligned_forms(store, USER)
    check("a form built only from filler words is reported",
          any(b["id"] == skewed for b in bad_forms),
          f"reported={[b['id'][:8] for b in bad_forms]}")

    # 13c. a unit with no forms is reported as unreachable
    dark = unreachable_units(store, emb, USER, cfg)
    check("a unit with no question forms is reported as unreachable",
          any(d["id"] == orphan for d in dark),
          f"reported={[d['id'][:8] for d in dark]}")

    # 14. the read path answers the way the store says it should
    assistant = Assistant(store, emb, USER, [], None, 0.0, cfg)
    ans = assistant.answer("how long should the meat rest before slicing")
    check("the read path answers from the store", ans == store.get(d1)["content"], f"got {ans!r}")

    # 15. erasure: the unit, its forms and its retrievability are all gone
    gone = store.add_unit(
        user_id=USER, kind="fact", content="the user dislikes jazz",
        question_forms=["does the user like jazz"],
        source_kind="conversation", source_trust=95, confidence=0.9, valid_from=T0)
    check("a unit is findable before it is forgotten",
          gone in [c["id"] for c in retrieve_candidates(store, emb, "does the user like jazz", USER)])
    ok = store.forget(gone, reason="user asked")
    check("forget() reports that it deleted the unit", ok)
    check("a forgotten unit is gone from the store", store.get(gone) is None)
    check("a forgotten unit has no question forms left", not store.forms(gone))
    check("a forgotten unit is no longer retrievable",
          gone not in [c["id"] for c in
                       retrieve_candidates(store, emb, "does the user like jazz", USER)])
    trow = next((t for t in store.tombstones(USER) if t["unit_id"] == gone), None)
    check("a tombstone records the erasure",
          trow is not None and trow["reason"] == "user asked")
    check("the tombstone keeps a hash and not the content",
          trow is not None and bool(trow["content_hash"])
          and "jazz" not in (trow["content_hash"] or ""))

    s = store.stats(USER)
    store.close()
    leftovers = [f for f in os.listdir(tmp) if f != "memory.db"]
    check("the store closes into a single file", not leftovers, f"extra files={leftovers}")

    print()
    print("REPORT")
    print("-" * 78)
    print(f"database file       {path}")
    print(f"units               {s['units']} (live {s['units_live']}, superseded {s['superseded']}, "
          f"without forms {s['units_without_forms']})")
    print(f"question forms      {s['question_forms']}")
    print(f"file size           {s['bytes']/1024:.1f} KiB")
    print()
    for name, status, detail in results:
        print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))
    print("-" * 78)
    failed = [r for r in results if r[1] == FAIL]
    print(f"{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
