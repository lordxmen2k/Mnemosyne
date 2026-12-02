# Self-updating, memory-bearing assistant on one 12 GB GPU

One SQLite file for memory. No server, no extension, no daemon.

    python3 selftest.py          # end-to-end check, 8 assertions
    python3 planner.py           # VRAM, wall-clock, breakeven, KV cache, precision
    python3 planner.py --tok-s 12000   # use your own measured throughput

## Files

| file | what it is |
|---|---|
| `store.py` | the embedded memory store: units, prospective question forms, bi-temporal validity, links, provenance, hybrid retrieval |
| `selftest.py` | end-to-end check of both channels, supersession and the validity filter |
| `planner.py` | feasibility calculator for a 12 GB card |
| `ARCHITECTURE.md` | the full specification |
| `report.txt` | planner output as run |

## The store in one paragraph

`MemoryStore` is a thin wrapper over a SQLite file. A memory unit is an atomic
note with enriched attributes, four timestamps for bi-temporal validity, and a
provenance chain. The retrieval surface is `unit_question_form`: at write time
the model generates the ways a fact will be asked, and those phrasings are
embedded and indexed in their own table. A query is matched against the
question, not against the fact's own wording. That is why a terse extracted fact
("220C; fan off; 25 min") still wins against a natural-language web document
when the user asks "what temperature do I preheat the oven to".

```python
from store import MemoryStore

st = MemoryStore("memory.db")
uid = st.add_unit(
    user_id="u1",
    kind="fact",
    content="220C; fan off; 25 min",
    question_forms=["what temperature should the oven be",
                    "how hot do I preheat for the roast"],
    source_kind="conversation",
    source_ref="session-42:turn-11",
)
for hit in st.search("what temperature do I preheat the oven to", "u1"):
    print(hit.score, hit.content)
```

Swap the embedder for a real model by passing `embed_fn=` to `MemoryStore`.
The default is a deterministic offline hashing embedder: it proves the
plumbing, not semantics.

Apache-2.0.
