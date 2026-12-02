#!/usr/bin/env python3
"""
End-to-end check of the embedded memory store.

The scenario is the one that matters for this system: a terse fact extracted
from a conversation ("220C; fan off; 25 min") must outrank a natural-language
web document that shares vocabulary with the user's question, and a
conversation correction must supersede the older fact without deleting it.

  python3 selftest.py
"""

import os
import sys
import tempfile
from datetime import datetime, timedelta

from store import MemoryStore, utcnow

PASS, FAIL = "PASS", "FAIL"
results = []


def check(name, ok, detail=""):
    results.append((name, PASS if ok else FAIL, detail))
    return ok


T0 = "2026-01-01T00:00:00+00:00"   # first oven fact
T1 = "2026-06-01T00:00:00+00:00"   # correction
TMID = "2026-03-01T00:00:00+00:00"  # strictly between


def main():
    tmpdir = tempfile.mkdtemp(prefix="memstore-")
    path = os.path.join(tmpdir, "memory.db")
    st = MemoryStore(path)
    user = "u1"

    # --- channel 1: a terse fact extracted from conversation ---------------
    f1 = st.add_unit(
        user_id=user, kind="fact", content="220C; fan off; 25 min",
        question_forms=["what temperature should the oven be",
                        "how hot do I preheat for the roast",
                        "what oven setting did she use"],
        source_kind="conversation", source_ref="session-42:turn-11",
        confidence=0.9, valid_from=T0)

    # --- channel 2: acquired topic knowledge with natural wording ----------
    d1 = st.add_unit(
        user_id=user, kind="doc_chunk", scope="topic:cooking",
        content="Always preheat the oven to 180C for cakes, then let it rest before slicing",
        question_forms=["what temperature should I use for a cake",
                        "how long do cakes need to cool"],
        source_kind="web", source_ref="https://example.org/cake-oven",
        source_trust=80, confidence=0.8, valid_from=T0)
    st.link(d1, f1, "elaborates")

    q = "what temperature do I preheat the oven to"

    # The naive surface: match the stored wording.
    c_hits = st.search(q, user, k=5, target="content")
    c_rank = next((i for i, h in enumerate(c_hits) if h.unit_id == f1), None)
    c_top = c_hits[0].unit_id if c_hits else None

    # The designed surface: match the question the fact will be asked as.
    q_hits = st.search(q, user, k=5, target="question")
    q_rank = next((i for i, h in enumerate(q_hits) if h.unit_id == f1), None)

    check("content surface ranks the web document first",
          c_top == d1, f"top={c_top} doc={d1}")
    check("content surface does NOT surface the personal fact first",
          c_rank is None or c_rank > 0, f"rank of personal fact={c_rank}")
    check("question-form surface ranks the personal fact first",
          q_rank is not None and q_rank == 0,
          f"rank={q_rank}; top={q_hits[0].unit_id if q_hits else None}")

    # --- acquired topic knowledge through the same path ---------------------
    t_hits = st.search("how long should I let the cake cool", user, k=5,
                       scope="topic:cooking")
    check("acquired topic fact retrieved from the same store",
          bool(t_hits) and t_hits[0].unit_id == d1,
          f"top={t_hits[0].unit_id if t_hits else None} wanted={d1}")

    # --- supersession -------------------------------------------------------
    f2 = st.add_unit(
        user_id=user, kind="fact", content="230C; fan off; 30 min",
        question_forms=["what temperature should the oven be",
                        "how hot do I preheat for the roast",
                        "what oven setting did she use"],
        source_kind="conversation", source_ref="session-44:turn-3",
        confidence=0.95, valid_from=T1)
    st.supersede(f1, f2, compound_content="220C; fan off; 25 min, until changed to 230C")

    now = utcnow()
    after = st.search("what temperature should the oven be", user, k=5, now=now)
    check("superseded fact excluded after the correction",
          bool(after) and after[0].unit_id == f2 and all(h.unit_id != f1 for h in after),
          f"top={after[0].unit_id if after else None}")

    old_row = st.get(f1)
    check("superseded row retained with a closed validity window",
          old_row is not None and old_row["valid_to"] == T1
          and old_row["superseded_by"] == f2,
          f"valid_to={old_row['valid_to'] if old_row else None} superseded_by={old_row['superseded_by'] if old_row else None}")

    hist = st.search("what temperature should the oven be", user, k=5, now=TMID)
    hist_ok = bool(hist) and any(h.unit_id == f1 for h in hist)
    check("old fact retrievable at a timestamp before the correction", hist_ok,
          f"hits={[h.unit_id for h in hist]}")

    # --- hit accounting -----------------------------------------------------
    st.hit_form(f2, "what temperature should the oven be")
    forms = st.forms(f2)
    check("question-form hit counts recorded",
          bool(forms) and forms[0]["hit_count"] >= 1,
          f"top form hit_count={forms[0]['hit_count'] if forms else None}")

    s = st.stats(user)
    print()
    print("REPORT")
    print("-" * 78)
    print(f"database file       {path}")
    print(f"units               {s['units']} (live {s['units_live']}, superseded {s['superseded']})")
    print(f"question forms      {s['question_forms']}")
    print(f"links               {s['links']}")
    print(f"file size           {s['bytes']/1024:.1f} KiB")
    print()
    print("query:", q)
    print(f"  content surface     rank of personal fact = {c_rank}, top = {c_top}")
    print(f"  question surface    rank of personal fact = {q_rank}")
    print()
    for name, status, detail in results:
        print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))
    print("-" * 78)
    failed = [r for r in results if r[1] == FAIL]
    print(f"{len(results) - len(failed)}/{len(results)} checks passed")
    st.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
