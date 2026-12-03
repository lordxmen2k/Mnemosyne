# Mnemosyne

**A self-contained memory and self-consolidation system for small language models.**

Mnemosyne is the Greek word for memory, and the mother of the Muses. It is also
what this repository is: one SQLite file that holds what a user said and what
the agent learned, and a gated loop that distills that memory into the model's
weights without ever letting the model overwrite itself unchecked.

- Apache-2.0
- Python 3.11+, numpy. No server, no container, no extension, no daemon.
- The whole memory is one file you can copy, version and back up.

---

## Files

| file | what it is |
|---|---|
| `store.py` | the embedded memory store: units, prospective question forms, bi-temporal validity, links, provenance, probes, adapters, hybrid retrieval |
| `pipeline.py` | the gated consolidation loop: selection, distillation, adapter training, five gates, promotion, lineage, rollback |
| `example_gated_loop.py` | the whole system end to end, narrated stage by stage |
| `selftest.py` | end-to-end check of the store and the read path: both channels, supersession, validity, provenance, guards |
| `verify.py` | verification harness: runs every program, checks determinism, promotion isolation, rollback and repository hygiene |
| `planner.py` | feasibility calculator for a 12 GB card |
| `bench_index.py` | measures the retrieval surfaces (content vs question forms vs both) on your corpus with your encoder |
| `local_agent.py` | the conversational runner: short-term context plus long-term memory, over a local model endpoint |
| `train_adapter.py` | the production LoRA path: fits an adapter on the corpus a consolidation produced |
| `ARCHITECTURE.md` | the full specification |
| `WALKTHROUGH.md` | the guided tour, with every number produced by running the example |
| `report.txt` | planner output as run |

## The problem

A deployed assistant can hold a conversation and forget it. Put what the user
told you in the weights and you get catastrophic forgetting: the new fact
overwrites the old capability. Keep it in context and you pay for it on every
query and lose it when the session ends. Google Research's "Sleep Framework"
(arXiv 2606.03979) proposes a third option -- an offline phase that consolidates
context into parameters and then rehearses on self-generated data. It is an
interesting mechanism with small margins, no released code, and two independent
attempts to reproduce it failed or inverted its central result.

Meanwhile the parts of the idea that actually matter for a product are not
research problems at all: write the memory down somewhere auditable, key it so
it can be found, correct it without erasing it, and only then decide whether the
weights need to change at all.

Mnemosyne takes that position. The store is authoritative. The weights are a
cache.

---

## What it does

Two channels, one write path, one read path.

    conversation  ─┐
                   ├─>  memory unit  ─>  question forms  ─>  store  ─>  retrieval
    topic crawl  ─┘         │                                        │
                             └────────> consolidation ─> gate ─> adapter

**Conversation.** Every turn is written. A nightly reflection pass distils
sessions into atomic facts, preferences, procedures and episodes, each with the
ways it will actually be asked.

**Topic acquisition.** Give it a topic and it plans a curriculum, researches it,
strips the boilerplate, screens for poisoning, and writes what it finds into the
same store, scoped to that topic. This is the "I know kung fu" step: the agent
teaches itself a subject it was not built with.

**One read path.** A personal question and a topic question draw the same
retrieval budget, the same citation discipline and the same abstention rule.
The store wins when the two disagree, because the store has an audit trail and
a deletion path.

---

## Quickstart

```bash
python3 selftest.py     # 26 end-to-end checks, no model or network needed
```

```python
from store import MemoryStore, HashingEmbedder
from pipeline import retrieve_candidates

st = MemoryStore("memory.db")
emb = HashingEmbedder()
uid = st.add_unit(
    user_id="u1",
    kind="fact",
    content="220C; fan off; 25 min",
    question_forms=["what temperature should the oven be",
                    "how hot do I preheat for the roast"],
    source_kind="conversation",
    source_ref="session-42:turn-11",
)
for hit in retrieve_candidates(st, emb, "what temperature do I preheat the oven to", "u1"):
    print(round(hit["similarity"], 4), hit["content"])
```

Swap in a real encoder with `MemoryStore("memory.db", embed_fn=my_encoder)`.
The bundled `HashingEmbedder` is deterministic and offline: it proves the
plumbing, not the semantics.

---

## The store

One SQLite file. Ten tables, plus an FTS5 index over the question forms.

| table | role |
|---|---|
| `memory_unit` | the atomic note: content, attributes, four timestamps, provenance, confidence, consent |
| `unit_question_form` | the retrieval surface: the phrasings a fact will be asked as, each with its own embedding |
| `unit_link` | one-hop Zettelkasten links for multi-hop questions |
| `unit_provenance` | which source unit or document a fact came from |
| `consolidation_run` | one row per consolidation, with metrics and the gate result |
| `adapter` | versioned adapters with parent lineage and dataset hash |
| `adapter_activation` | which adapter serves which scope, and since when |
| `probe_suite` | the held-out probes a consolidation is measured against |
| `probe_result` | one row per probe outcome, per consolidation run |
| `tombstone` | the erasure audit trail: what was deleted, when, why, and a hash of the content |

Four timestamps give bi-temporal validity: `valid_from`/`valid_to` for when the
fact was true in the world, `created_at`/`expired_at` for when the system
learned and unlearned it. A fact that changed is invalidated, not deleted: a
correction closes the old unit's validity window, links it forward and rewrites
its text into the compound form ("220C; fan off; 25 min, until changed to 230C").
The old fact is still retrievable if you ask as of a time before the correction.

A fact the user asked to forget is the other case and gets the opposite
treatment. `forget()` deletes the row, its question forms, its links, its
provenance and its probes, and leaves a tombstone holding the id, the reason,
the time and a hash of the content -- never the content. An adapter trained on
the forgotten unit still holds it: only a retrain or a rollback removes it from
the weights.

### Why question forms are their own table

A terse fact extracted from a conversation -- "220C; fan off; 25 min" -- shares
no vocabulary with the question a user will actually ask. A natural-language
web document about oven temperatures shares plenty of vocabulary and wins the
naive content-matching retrieval. On the question-form surface the personal fact
wins instead.

That inversion is the argument for the schema, and `selftest.py` asserts it on
every run:

```
query: what temperature do I preheat the oven to
  content surface rank of personal fact = 1, top = <the web document>
  question surface    rank of personal fact = 0
```

---

## Consolidation and its gate

The only stage that touches weights is also the only stage that can be blocked.
Training examples are synthesised from memory units -- direct question-answer
pairs, prospective-question pairs, paraphrase variants, step derivations for
procedures -- and used to fit a fresh LoRA adapter over a frozen base. Measured
on a 12 GB card: 3.07 GPU-hours for 0.8B, 6.89 for 1.7B, 13.95 for 4B over a
60M-token corpus.

No adapter is served until it passes five gates.

| gate | question |
|---|---|
| G1 consolidation rate | does it answer without the source in context, on phrasings it has never seen? |
| G2 forgetting | does every previously passing memory unit still pass? |
| G3 non-regression | did general capability or another topic's suite move? |
| G4 provenance | does every training example resolve to a unit and a source? |
| G5 poison | is any example from a low-trust source without corroboration? |

G1 and G2 are the ones the literature tends to skip, and they are the ones that
matter: forgetting destroys *access*, not storage, so a model can hold a fact and
still fail to connect it to the question the user will ask next.

---

## Planner

`planner.py` computes the envelope for a 12 GB card: training VRAM by method
and model size, from-scratch pretraining wall clock, the cost of a topic
fine-tune, the train-in versus retrieve breakeven, KV cache and context headroom,
and the bf16 / FP8 / NF4 precision comparison. Every figure is computed from a
printed assumptions block.

```bash
python3 planner.py                    # full report
python3 planner.py --tok-s 12000      # use your own measured throughput
python3 planner.py --json
```

---

## Honest limits

- The bundled embedder is lexical. A real encoder changes the numbers, not the
  plumbing.
- Vector search is exact (numpy), not approximate. Fine at tens of thousands of
  units; upgrade to sqlite-vec, then LanceDB, then Postgres + pgvector.
- SQLite in WAL mode gives many readers and one writer. Right for a personal
  assistant or a single-writer nightly job; a multi-tenant service is where
  Postgres starts to earn its keep again.
- Validity windows resolve at one-second resolution.
- The consolidation, acquisition and poisoning pipelines in `ARCHITECTURE.md`
  are specified, not implemented. The store, the retrieval semantics and the
  self-test are implemented and run.
- Training on your own model's output will degrade it. Provenance and
  corroboration are not optional.

---

## The gated loop

`example_gated_loop.py` runs the whole thing and narrates it. The measured
result on four held-out probes: the pre-consolidation model answers 3 of 4,
the consolidated model answers 4 of 4, the consolidation rate is 1.000 against
a 1.000 ceiling, and the general questions the store cannot answer are
unchanged at 1.000. The one probe that changed is the one that matters: the
floor answered with a poisoned low-trust page, the consolidated system
answered with the trusted document, because it had only ever trained on
trusted sources.

A second run with a deliberately loosened filter is blocked by G4 (provenance)
and G5 (poison screen), and the adapter that was already serving is left
untouched. Fifteen checks pass, including a finite-difference check on the
training gradient, because a silently wrong gradient trains an inverted model
and still produces a plausible loss curve.

## Measuring it before you ship it

    python3 bench_index.py --demo
    python3 bench_index.py --facts facts.jsonl --queries queries.jsonl --model BAAI/bge-large-en-v1.5

Indexing a fact by the questions it will be asked as is not a general
improvement. It is coverage for vocabulary the fact does not use. Against a
corpus whose facts are already written in the words the users use, and whose
forms merely restate the content, it measures WORSE than content indexing
(-0.026 MRR in the bundled demonstration) because the extra vectors dilute the
candidate space. Measure it on your corpus with your encoder before you ship
it. The demonstration runs three corpora that differ only in that property,
and prints the numbers.

## Running it locally

    python3 local_agent.py chat --base-url http://127.0.0.1:8080/v1 --model Qwen3.1-4B
    python3 local_agent.py forget --once "the thing to forget"

One model server, one database file. Each turn retrieves from the store using
the question-form surface, asks the model for an answer with citations, and
writes the turn back as an episode. The nightly pass distils the day's
conversations into durable facts with the questions each will be asked as, the
consolidation gates and promotes them, and `train_adapter.py` fits a real LoRA
on the corpus it produced.

`LOCAL.md` has the whole setup: model choice, the llama.cpp and vLLM
invocations, the nightly cycle, a cron entry, and the measured cost table.

Without a model server, `--stub` runs the same wiring against a deterministic
stand-in, which is how the local path is tested in CI.

`forget` is the hard-delete path: it removes the unit and its forms from the
store and leaves a tombstone with a hash and a timestamp. It cannot reach into
an adapter that was trained on the forgotten unit, because the weights hold it
too -- that needs a retrain or a rollback, and the command says so when an
adapter is active.

## Verification

    python3 verify.py

Thirty-seven checks over the whole repository: every program runs and passes, two runs of the walkthrough produce byte-identical output, a consolidation that fixes a real failure is promoted, a consolidation that adds nothing is refused by G1, a loosened filter is blocked and leaves the serving adapter untouched, rollback returns to the parent, a forgotten memory stops being recalled while its tombstone keeps only a hash, and the repository has no stray database or adapter artefacts.

The self-test covers the store and the read path directly, including the integrity guards: a superseded unit is excluded from retrieval but still retrievable at a timestamp before the correction, a unit with no question forms is unreachable and reported, another user's unit never appears, a unit without consent is never served, a future-dated unit is not live, and supersede() refuses both a backwards validity window and double supersession.

## Status

```
store.py               implemented: the store, the read path and the erasure path
pipeline.py            implemented, covered by the self-test and the walkthrough
local_agent.py         implemented: the conversational runner and the forget command
train_adapter.py       implemented: the real LoRA path (torch, transformers, peft)
bench_index.py         implemented: the content-vs-forms index benchmark
example_gated_loop.py  implemented, 15/15 checks passing
selftest.py            26/26 checks passing
verify.py              37/37 verification checks passing
planner.py             implemented, tested
ARCHITECTURE.md        full specification
WALKTHROUGH.md         guided tour of the whole system
LOCAL.md               the conversation-only runbook
```

Apache-2.0. Copyright 2026 Tico Internet LLC.
