# Architecture: a self-updating, memory-bearing assistant on one 12 GB GPU

One SQLite file serves conversational memory and web-acquired topic knowledge.
The weights hold a derived copy. This document specifies the components, the
data model, the training loop, the promotion gate, the schedules and the
threat model.

The store is implemented and tested in `store.py`, exercised end to end by
`selftest.py`. The numbers come from `planner.py`.

Every claim that justifies a design choice is cited in section 12.

---

## 1. The invariant

Everything the user says and everything the system acquires enters through one
write path into one store, and is served by one read path with one token
budget. Adapters are a derived cache over the store, never the source of truth.

Why this is the load-bearing decision, not a tidiness preference:

* Forgetting destroys access, not storage. A fact written into weights 20 times
  over can retain 1% on its original question keys while the same fact supplied
  in the prompt recovers to 77-80%. Batch distillation did not restore
  reachability (25% against 28%, within noise). The store is therefore the
  only substrate that can be counted on for recall [4].
* If conversational facts and acquired facts live in separate substrates, they
  need separate evaluation suites, separate retrieval paths and separate
  deletion paths. One substrate means one probe suite covers both, which is
  what makes the loop affordable to operate [7].

---

## 2. Layer map

```
L7  control plane     jobs, adapter registry + lineage, audit log, budget meters
L6  evaluation        probe suite, forgetting suite, non-regression suite, poison screen
L5  consolidation     units -> training examples -> LoRA -> GATE -> promote
L4  acquisition       curriculum -> crawl -> extract -> curate -> store   (topics only)
L3  reflection        turns/docs -> memory units, question forms, conflicts
L2  store             one SQLite file: units, question forms, links, provenance (authoritative)
L1  read path         query -> retrieve -> compose -> cite -> abstain
L0  model             frozen base + swappable LoRA adapters
```

Dependency direction is downward except L5 and L6, which read from L2 and write
to L0. The store is the only component that must never be a derived artifact.

---

## 3. Data model and storage

The store is a single SQLite file. No server, no extension, no daemon, no
container: FTS5 for keyword search and numpy for exact vector similarity over
stored embeddings. The whole system is a directory with a model checkpoint, a
database file and a scheduler entry.

### 3.1 Schema

Implemented verbatim in `store.py`.

```sql
create table memory_unit (
  id               text primary key,
  user_id          text not null,
  scope            text not null default 'user',   -- 'user' | 'topic:<slug>'
  kind             text not null,                  -- fact|procedure|preference|episode|doc_chunk
  content          text not null,                  -- canonical statement
  keywords         text not null default '',
  tags             text not null default '',
  contextual_desc  text,
  source_kind      text not null,                  -- conversation|web|model|human
  source_ref       text,
  source_trust     integer not null default 50,
  valid_from       text not null,
  valid_to         text,
  created_at       text not null,
  expired_at       text,
  superseded_by    text references memory_unit(id),
  confidence       real not null default 0.5,
  corroborations   integer not null default 0,
  sensitivity      text not null default 'internal',
  consent_state    text not null default 'granted',
  access_count     integer not null default 0,
  last_accessed    text,
  embedding        blob,
  dim              integer not null default 0
);
create index idx_unit_user_scope on memory_unit(user_id, scope, valid_to);

-- The retrieval surface: the QUESTION a fact will be asked as, with its own
-- embedding. A query is matched here, not against the fact's own wording.
create table unit_question_form (
  unit_id   text not null references memory_unit(id) on delete cascade,
  form      text not null,
  kind      text not null default 'paraphrase',  -- direct|first_person|implicit|counterfactual
  embedding blob,
  dim       integer not null default 0,
  hit_count integer not null default 0,          -- which phrasing actually surfaced the fact
  primary key (unit_id, form)
);

create table unit_link (      -- Zettelkasten-style links for multi-hop
  src text not null references memory_unit(id) on delete cascade,
  dst text not null references memory_unit(id) on delete cascade,
  relation text not null default 'related',
  primary key (src, dst, relation)
);

create table unit_provenance ( -- chain of sources behind a fact
  unit_id  text not null references memory_unit(id) on delete cascade,
  src_unit text not null default '',
  role     text not null,
  ref      text not null default '',
  primary key (unit_id, src_unit, role, ref)
);

create table consolidation_run (
  id text primary key, adapter_id text, scope text not null,
  units_in integer not null, tokens_in integer not null, adapter_path text,
  metrics text, gate_result text, promoted integer not null default 0,
  created_at text not null default (datetime('now'))
);

create table adapter (
  id text primary key, path text not null, base_model text not null,
  parent_id text references adapter(id), dataset_hash text not null,
  created_at text not null default (datetime('now'))
);

-- Held-out evaluation set. Kept OUT of unit_question_form on purpose: a
-- form that appears in training can never measure whether a consolidation
-- worked.
create table probe_suite (
  id         text primary key,
  unit_id    text not null references memory_unit(id) on delete cascade,
  form       text not null,
  kind       text not null default 'held_out',
  created_at text not null default (datetime('now'))
);

create table probe_result (
  id         text primary key,
  run_id     text not null,
  unit_id    text not null,
  form       text not null,
  correct    integer not null,
  created_at text not null default (datetime('now'))
);

create table adapter_activation (
  id          text primary key,
  user_id     text not null,
  scope       text not null,
  adapter_id  text not null references adapter(id),
  active      integer not null default 1,
  created_at  text not null default (datetime('now'))
);

create virtual table unit_fts using fts5(
  unit_id UNINDEXED, content, keywords, tags, contextual_desc,
  tokenize='porter unicode61');

create virtual table question_fts using fts5(
  unit_id UNINDEXED, form, tokenize='porter unicode61');
```

Four timestamps are the bi-temporal model: `valid_from`/`valid_to` record when
the fact was true in the world, `created_at`/`expired_at` record when the
system learned and unlearned it [10]. Facts are invalidated, never deleted, and
an invalidated unit's `content` is rewritten into the compound form
("220C; fan off; 25 min, until changed to 230C") [10].

### 3.2 The three fields that do the work

#### What the question-form surface is worth, and when

The question-form surface is not a general improvement to retrieval. It is
coverage for vocabulary a fact does not use, and it is paid for in write-time
embeddings, an LLM call per fact, and a larger index to search. Whether it
pays is a measurement, not a design decision, and `bench_index.py` makes that
measurement directly. Three corpora, the same facts and the same questions,
differing only in whether the stored wording covers the words the questions
use:

| corpus | content MRR | forms MRR | delta |
|---|---|---|---|
| A: wording does not cover the questions | 0.761 | 1.000 | +0.239 |
| B: wording does cover the questions | 0.854 | 1.000 | +0.146 |
| C: forms that only restate the content | 0.854 | 0.828 | **-0.026** |

Corpus C is the important one. When the fact is already written in the words
the user uses, and the forms merely restate it, the extra vectors add no
vocabulary and dilute the candidate space, and the forms surface is measurably
WORSE. That is the case a semantic encoder plus self-describing facts lands
in, and it is why this surface has to be measured per corpus and per encoder
rather than assumed. The bundled demonstration uses a lexical encoder, so its
numbers are a property of that encoder, not a general result.


**`unit_question_form` rows** are what make recall work. At write time the
model generates the ways this fact will actually be asked: direct,
first-person, implicit, counterfactual, paraphrase. These are embedded and
indexed in their own table, and they are the training targets in section 6.
LongMemEval's own analysis found that using extracted user facts as retrieval
keys rather than raw memory values improves recall@k by 9.4% and downstream
answer accuracy by 5.4% [13]. Cortex does the stronger version, generating
prospective queries to anticipate how context will be used, and recovers 88.9%
of the context-induced gain after 50 sequential edits while retaining 99.8% of
non-target performance [11].

They need their own table because they are a different kind of object from the
fact: the fact is what is true, the question form is how it will be asked.
Storing them as a JSONB column would put the retrieval surface outside the
reach of vector search entirely.

**`contextual_desc` + `keywords` + `tags` + one-hop links** follow the A-Mem
note format, and the embedding is computed over content plus those enriched
fields, not over the raw content alone [9]. Link generation is also A-Mem's,
and it is what makes multi-hop questions answerable.

**`valid_from`/`valid_to` + `superseded_by`** are how corrections are
handled. A contradicting unit does not overwrite the old one: the old unit's
validity window closes at the new unit's `valid_from`, its `expired_at` is
set, and both rows stay [10]. In the one independent reproduction that tested
revised facts, a simple `valid_from` column beat the learned method and cost
less [36].

### 3.3 Retrieval surface, ranking rules and the failures they prevent

Retrieval fuses two lists with reciprocal rank fusion: an FTS5 BM25 list over
the question forms and the unit text, and a vector list over the same
surfaces. Two rules were added after testing, and both exist because the
obvious implementation was wrong.

**A similarity floor on the vector list.** Without one, every unit in the
user's scope receives a rank, so units sharing no vocabulary with the query
still enter the results and dilute the ranking. The floor drops candidates
below a minimum cosine similarity before ranking.

**A multiplicative personal prior.** A user's own statement outranks a web page
that happens to share vocabulary with the query. The prior multiplies the fused
score by a small factor rather than adding to it: an additive bonus larger than
a single rank-fusion contribution swamps the ranking signal instead of
breaking a tie.

**The test that justifies both.** A terse fact extracted from a conversation
("220C; fan off; 25 min") shares no vocabulary with the question the user will
actually ask ("what temperature do I preheat the oven to"). A natural-language
web document about oven temperatures shares plenty of vocabulary and wins the
naive content-matching retrieval. On the question-form surface the personal
fact wins instead. That inversion is the whole argument for the schema, and
`selftest.py` asserts it on every run.

### 3.4 Storage operations

**Lock the embedding model early.** Both the unit embedding and the question
form embedding depend on it. Changing embedding models means re-embedding the
entire store and the entire question-form table, and the question forms are
the retrieval surface, so this is the most expensive migration in the system.

**The file is the single point of failure.** If it is lost, the memory is lost,
even though the weights still contain facts that cannot be enumerated, audited
or deleted. Back it up on the same schedule you back up user data. One file
makes this trivial, which is the second benefit of the embedded choice.

**Timestamp resolution is one second.** Validity windows at second granularity
are fine for human-scale facts and useless for sub-second ordering. If you need
better, widen the timestamp format rather than the schema.

**Scale-up path.** Exact numpy cosine over the user's scope is fine at tens of
thousands of units and degrades linearly beyond that. When it becomes the
binding constraint, the upgrade order is: sqlite-vec for an in-process ANN
index, then LanceDB for a columnar engine, then Postgres plus pgvector when you
need transactional joins across tenants [26]. Do not start above SQLite: a
dedicated vector service gave 0.981 recall against pgvector's 0.924 on a
one-percent-filtered query, at 6.7x the latency, and that gap only matters at
a scale this design does not target [25].

---

### 3.4b Erasure is not supersession

Supersession closes a validity window and keeps the row. That is the right
behaviour for a fact that changed, and the wrong behaviour for a fact the user
asked to forget.

The store therefore has two deletion paths, and they are not the same thing:

| | supersede | forget |
|---|---|---|
| the fact | stays, with its window closed | the row, its question forms, its links, its provenance and its probes are removed |
| the audit trail | the row is the audit trail | a tombstone records the id, the user, the reason, the time and a hash of the content |
| the content | readable | gone; the tombstone holds a hash, not the text, so the audit trail cannot leak it |
| the weights | unaffected | UNAFFECTED: an adapter trained on the forgotten unit still holds it, and only a retrain or a rollback removes it from there |

That last row is the reason the gates exist and the reason erasure is a
two-step operation: delete the row, then rebuild the adapter. A system that
lets a model write its own weights needs a hard-delete path, because a
superseded fact is history and a forgotten fact is not.

### 3.5 The consolidation pipeline as implemented

The loop in sections 4 to 7 is implemented in `pipeline.py` and exercised end to
end by `example_gated_loop.py`, which is narrated in `WALKTHROUGH.md`. Three
parts of it are miniature stand-ins for production, and they are labelled as
such in the code:

* the distiller is a deterministic template in place of the LLM synthesizer,
  taking the same input and producing the same artifact;
* the adapter is a low-rank projection of the frozen encoder in place of a
  LoRA on a frozen LLM, trained by gradient descent with a stability anchor,
  and it re-ranks retrieved candidates rather than generating text;
* the encoder is a hashing trick, so it proves the plumbing and not the
  semantics.

The gates, the promotion rule, the lineage, the rollback and the failure path
are the real ones. `local_agent.py` puts the loop behind a conversational
front end, and `train_adapter.py` is the production LoRA path that consumes
the corpus a promotion writes. The measured run: floor 0.75, consolidated 1.00 on four
held-out probes, consolidation rate 1.000, general probes 1.000 unchanged,
all five gates passing, a promoted adapter with a dataset hash and a parent,
and a second run with a loosened filter blocked by G4 and G5 with the active
adapter left untouched.

## 4. Write path

Two sources, one schema, one reflection pass. The only difference between a
conversation and a topic crawl is `source_kind` and `scope`.

### 4.1 Conversation
Turns stream in. At session end the buffer is emitted as an `episode` unit
plus candidate facts. Raw turns are retained verbatim in an append-only record
that consolidation never deletes; recall draws on facts and raw excerpts [17].

### 4.2 Topic acquisition

This is the "Neo downloads the skill" step, and it is a published pipeline.

1. **Curriculum.** Produce a JSON curriculum: topic entries with name, summary,
   prerequisites, objectives, difficulty, and the sub-questions to cover. This
   is ALAS stage 1, and the artifact-based contract is what makes the loop
   restartable [1].
2. **Research.** Search API plus fetch, with a per-source trust tier.
3. **Extraction.** Main-content extraction with user-submitted comment
   regions stripped, language and quality filters, dedupe [1][21].
4. **Curation.** Date extraction, contradiction checks against units already
   in the store, trust-tier weighting, corroboration counting, poison screen.
5. **Emit.** `doc_chunk` units scoped to the topic, plus extracted facts
   scoped to the topic, each with the URL and retrieval timestamp in
   `source_ref`.

ALAS reports post-cutoff question-answering accuracy rising from about 15% to
about 90% on Python releases and from 0-10% to 85% on security CVEs with one
or two iterations and no manual dataset curation [1]. Treat that as the
reference for what a working acquisition loop returns, not as a promise for
any domain.

### 4.3 Self-checks on the memory

Two checks run against the store, because the two ways a memory dies quietly
are both invisible until someone tries to use it:

* **a form built only from filler words.** A question form always retrieves
  its own unit, so asking the form cannot reveal that nobody would ever ask
  it. What can be checked is whether the form says anything: "what did the
  user say about that" is a form nobody will use, and it leaves a fact that
  exists and cannot be found.
* **a unit its own forms cannot retrieve.** The same failure measured from
  the other side: if the retrieval floor rejects every form the unit carries,
  the unit is unreachable.

Both are reported by `unreachable_units()` and `misaligned_forms()`, and
both are checked in `selftest.py`.

### 4.4 Reflection (nightly)
For each user and each active topic: distill turns and documents into candidate
units, generate question forms, detect conflicts against existing units, write
with validity windows, and mark eligible units for consolidation.

Eligibility: confidence above threshold, and either corroborated by two
sources or from a source above the trust floor. Model-generated text is never
eligible without a human or verified source behind it, because indiscriminate
training on generated content causes irreversible degradation of the tails of
the distribution [19].

---

## 5. Read path

```
query
  -> intent router (chitchat | recall | topic | new request | out of scope)
  -> hybrid retrieval
       vector similarity over question-form embeddings (the retrieval surface)
       FTS5 BM25 over the question forms, as a tie-breaker
       one-hop graph expansion over unit_link
       validity filter: valid_from <= now AND (valid_to IS NULL OR valid_to > now)
       consent filter
     fixed budget, default 1.5k-2k tokens
  -> compose answer, cite unit ids and source refs
  -> abstain if retrieval confidence is below threshold
```

The keyword channel searches the FORMS, not the content, and that is
deliberate. A terse fact's own wording is not the text a user queries with, and
matching content hands the answer to whichever document happens to share the
query's vocabulary: a user's own roast setting loses to a web page about cakes
that happens to contain the words oven, preheat and temperature. The store
therefore keeps no content keyword index at all. The only keyword index is
over the question forms.

Both channels are served identically. A conversational question and a topic
question draw the same budget and the same citation discipline. The adapter
supplies style and zero-marginal-cost availability; the store supplies the
facts and the provenance. When they disagree, the store wins, because it is
the copy with an audit trail and a deletion path.

Abstention is a first-class output, scored separately by LongMemEval [13]: a
memory that never says "I don't have that" is worse than one that does,
because a confabulated preference is indistinguishable from a remembered one
to the user.

---

## 6. Consolidation (the weight-update step)

This is the only stage that touches weights, and it is the only stage that can
be gated.

### 6.1 Training example synthesis
For each eligible unit, generate:
* direct QA pairs (fact -> question -> answer)
* **prospective-question pairs** (`unit_question_form.form` -> answer): the
  load-bearing set, because it is what repairs question-keyed recall [11][13]
* paraphrase variants for surface robustness
* for procedures, step derivations rather than single answers

### 6.2 Training
Fresh LoRA adapter per cycle over the frozen base: rank 16-32, bf16, gradient
checkpointing, 2-3 epochs, attention projections only. Measured cost on the
12 GB card, from `planner.py`:

| base | train tokens | GPU-hours | training VRAM |
|---|---|---|---|
| 0.8B | 60M | 3.07 | 5.3 GB |
| 1.7B | 60M | 6.89 | 6.9 GB |
| 4B | 60M | 13.95 | 11.2 GB |

Keep the base in bf16 and a 1.7B-4B model. NF4 takes a 9B base from
"does not fit" to "fits with 3.5 GB spare", but 4-bit quantization degrades
long-context retrieval specifically, and by more at small scale: BNB-nf4 lost up
to 59% on OneRuler and over 15% on RULER for 8B-class models, while Qwen-2.5-7B
lost 6.8% on average against 2.0% for the 32B [41]. FP8 is the safe speed lever
if the card has the tensor cores, at 1.27x-1.55x over bf16 with no measurable
degradation [23]. Do not quantize the adapter; it is about 6M parameters and
the optimizer states stay fp32 regardless.

An optional second stage applies preference optimisation to failed probes:
preferred = the reference answer, rejected = the model's prior answer. This is
ALAS stage 5 and it targets exactly the residual errors the first stage left
[1].

### 6.3 The promotion gate
No adapter is served until it passes. This is the step the sleep framework never
performed, because it reported no with-context upper bound and therefore could
not compute a consolidation rate at all [6].

* **G1 consolidation rate.** On held-out probe phrasings never used at write
  time, compare no-context accuracy after consolidation against the
  with-context ceiling and the no-context floor. Promote only above a set
  threshold (start at 0.6 of the floor-to-ceiling gap).
* **G2 forgetting.** Re-probe every unit that previously passed. Any unit that
  falls below its threshold blocks promotion. Forgetting is an access
  property, so this must be measured per unit, not in aggregate [4].
* **G3 non-regression.** Fixed general-capability suite plus the topic suites
  of other adapters. Drops beyond tolerance block promotion. Drift
  diagnostics exist for this: centered kernel alignment, routing gate drift for
  sparse MoE, semantic output drift for closed models [31].
* **G4 provenance.** Every training example resolves to a unit id and a source.
  An example without a source is a build failure, not a warning.
* **G5 poison.** No example derives from a below-floor trust source without
  corroboration.

Promotion writes an `adapter` row with parent, dataset hash and metrics.
Rollback is repointing to the parent row.

---

## 7. Schedules

| cadence | job |
|---|---|
| streaming | turn ingest, index update, access counters |
| session end | episode summary, candidate fact extraction |
| nightly, per user | reflection, unit writes, conflict resolution |
| nightly, batched | consolidation run over eligible units, gate, promote |
| on demand, per topic | curriculum, acquisition, reflection, consolidation, gate, promote |
| weekly | consolidation-rate trend per topic, drift metrics, store growth, poison-screen review |

Nightly consolidation across 1,000 users costs about 0.04 GPU-hours, because
the expensive part is the reflection pass and the acquisition crawl, not the
adapter fit. Store growth is about 26 GB per year for 1,000 users at three
1,500-token sessions per day, roughly 27 MB per user per year. Both figures
come from section 10.

---

## 8. Threat model

The crawl-and-train loop is an attack surface on the user's own agent, and
this is measured, not speculative.

* Poisoning 0.1% of a pretraining corpus implants a remote-code-execution
  backdoor in an agent that survives an otherwise clean SFT, DPO and RLVR
  pipeline. At a 0.0005% rate (2,500 documents in a 100B-token corpus) the
  backdoor is weakened but still fires on 1.4% of prompts in a single-seed 4B
  run. Attack success rises monotonically with model scale [20].
* Public comment sections are a viable injection channel into web-scale
  crawls. An estimated 0.15% inclusion probability over Common Crawl can
  affect more documents than the entire Wikipedia slice of Dolma 3 (0.067%)
  [21].

Controls, in order of how much they buy:

1. Comment-aware extraction: strip or separately filter user-submitted regions.
2. Provenance-aware filtering: trust tiers; downweight pages with open,
   unauthenticated submission forms.
3. Temporal consistency checks: compare page snapshots across crawl epochs.
4. Corroboration requirement for high-impact facts before consolidation
   eligibility.
5. Never train on model-generated text without a verified source [19].
6. Deployment-time: sandbox tool execution, allow-list plus human confirmation
   for high-risk actions, action classifiers before execution [20].

Licensing: Common Crawl grants a limited licence for its service and crawled
content, its crawler obeys robots.txt, and derived sets such as C4 carry
ODC-BY plus the Common Crawl terms [22]. That licence does not settle whether
training on a given crawled page is lawful in your jurisdiction, and the pages
remain subject to their owners' rights [22]. A personal crawl of arbitrary
recipe sites is your own exposure; a licensed or open corpus is the low-risk
path.

---

## 9. Build order

| phase | deliverable | gate to the next phase |
|---|---|---|
| 0 | store + read path + conversation ingest, no weights touched | probe recall@k and answer accuracy on PersonaMem-v2 [16], LongMemEval [13], LoCoMo-Conv [15] |
| 1 | reflection, units, question forms, conflict resolution | recall@k gain over raw-history retrieval; revision correctness against valid_from |
| 2 | consolidation + gate G1-G5 | consolidation rate above threshold; zero unit-level forgetting regressions |
| 3 | topic acquisition loop | post-cutoff accuracy on a held-out topic, against an ALAS-style baseline [1] |
| 4 | autonomous scheduling, preference stage, poison screening | cost per topic under budget; poison screen recall on a red-team set |

Phase 0 is where most of the value lands and it is the cheapest. A system that
only does phases 0 and 1 already answers conversational and topic questions
from one store with citations, and the numbers show retrieval on a good store
is around 92-94% on the standard benchmarks [2][3].

---

## 10. Numbers used in the schedules

* 1,000 users, 3 sessions per day, 1,500 tokens per session: 4.5M tokens
  ingested per day.
* Durable facts extracted per night: 360k tokens.
* Nightly consolidation: 0.037 GPU-hours for all 1,000 users, one adapter.
* Store growth: 26 GB per year for 1,000 users, 26.6 MB per user per year,
  at 17 bytes per token for raw text plus fp16 embeddings.

---

## 11. Hardware envelope

From `planner.py` (run locally, report committed in the repo):

* Full fine-tuning does not fit for anything above 0.6B on 12 GB with fp32
  AdamW (12.6 GB at 0.6B). 8-bit AdamW without an fp32 master copy fits 0.6B
  and 0.8B. LoRA fits 0.8B (5.3 GB), 1.7B (6.9 GB) and 4B (11.2 GB). QLoRA
  fits 9B (8.5 GB).
* Pretraining from scratch is not competitive: a 0.8B model at Chinchilla's 20
  tokens per parameter is 16B tokens, about 34 days of continuous runtime on
  this card; at 100 tokens per parameter it is about 170 days.
* Serving: 4B class in bf16 with an 8k context is 8.7 GB total including KV
  cache; 32k context is 10.8 GB; 128k does not fit. 1.7B class fits 32k
  comfortably.
* Train-in versus retrieve breaks even at roughly 70 queries on your own
  hardware at 500 retrieved tokens per query, and roughly 920 queries on a
  rented GPU, for a 30M-token topic corpus.

Base model choice: a 0.8B-4B Apache-2.0 or fully-open model. SmolLM3-3B
publishes its data and recipe, which matters if the point is reproducibility
[24]; the Qwen3.5 0.8B-4B line is stronger per parameter [24].

The pretraining substrate for the architecture in the sleep framework is HOPE:
self-modifying Titans plus a continuum memory system, trained from scratch at
760M and 1.3B parameters on 30B and 100B tokens, with no official code release
[32][33]. Nothing in this document requires it. Memory Layers are the
lighter-weight alternative if you want extra parameter capacity in a frozen
model without an MoE [27].

---

## 12. References

1. Atreja, "ALAS: Autonomous Learning Agent for Self-Updating Language Models", arXiv 2508.15805. https://arxiv.org/html/2508.15805
2. Mem0, "Memory Evaluation" documentation. https://docs.mem0.ai/core-concepts/memory-evaluation
3. Particula Tech, "Mem0 vs Zep vs Letta vs Cognee: Which to Use in 2026". https://particula.tech/blog/agent-memory-frameworks-tested-mem0-zep-letta-cognee-2026
4. O'Neill, "Can a Language Model Learn Facts Continually in Its Weights?", arXiv 2607.11020. https://arxiv.org/html/2607.11020v1
5. Behrouz, Hashemi, Javanmard, Mirrokni, "Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories", arXiv 2606.03979. https://arxiv.org/html/2606.03979
6. "Language Models Need Sleep", ICLR 2026 submission PDF, OpenReview. https://openreview.net/pdf/05bbb74851e965f5199f45f83937d1c396f048c8.pdf
7. "Self-Improvement of Large Language Models: A Technical Report", arXiv 2603.25681. https://arxiv.org/html/2603.25681v2
8. Kim et al., "Why Does Self-Distillation (Sometimes) Degrade the Reasoning Capability of LLMs?", arXiv 2603.24472. https://arxiv.org/html/2603.24472v4
9. Xu et al., "A-Mem: Agentic Memory for LLM Agents", arXiv 2502.12110. https://arxiv.org/html/2502.12110
10. Rasmussen et al., "Zep: A Temporal Knowledge Graph Architecture for Agent Memory", arXiv 2501.13956. https://arxiv.org/html/2501.13956
11. Zhang et al., "Cortex: Consolidating Context into Parametric Memory", arXiv 2610.20399. https://arxiv.org/abs/2610.20399
12. Dennis, Shabahang, Guo, Patil, "Beyond Inference-Only Deployment: Comparing Weight-Based Consolidation Against Cascading Compaction", arXiv 2605.24657. https://arxiv.org/html/2605.24657
13. Wu et al., "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory", arXiv 2410.10813. https://arxiv.org/html/2410.10813
14. Maharana et al., "Evaluating Very Long-Term Conversational Memory of LLM Agents (LoCoMo)", arXiv 2402.17753. https://arxiv.org/html/2402.17753
15. "When Users Don't Ask: Benchmarking Context-Driven Memory Retrieval in Conversational Agents (LoCoMo-Conv)", arXiv 2609.03467. https://arxiv.org/html/2609.03467
16. "PersonaMem-v2: Towards Personalized Intelligence via Learning from User Interactions", arXiv 2512.06688. https://arxiv.org/html/2512.06688
17. "Reglos: A Self-Evolving Personal Memory Agent with Recursive Self-Improvement", arXiv 2611.06049. https://arxiv.org/html/2611.06049v1
18. Zou, "Can an LLM dream? Testing the overfitted brain hypothesis on an agent with text memory", arXiv 2611.21648. https://arxiv.org/html/2611.21648v1
19. Shumailov, Shumaylov, Zhao, "AI models collapse when trained on recursively generated data", Nature 631, 755-759 (2024). https://www.nature.com/articles/s41586-024-07566-y
20. "Agentic Backdoors via Pretraining Poisoning", arXiv 2610.37741. https://arxiv.org/pdf/2610.37741
21. "Pretraining Data Can Be Poisoned through Computational Propaganda", arXiv 2607.15267. https://arxiv.org/html/2607.15267
22. "Common Crawl: What It Contains, License, Legal Status". https://datapacts.com/datasets/common-crawl/
23. "LLMQ: Efficient Lower-Precision Pretraining for Consumer GPUs", arXiv 2512.15306. https://arxiv.org/html/2512.15306v1
24. "Best Open-Source Small Language Models (SLMs) in 2026". https://www.bentoml.com/blog/the-best-open-source-small-language-models
25. "Pinecone vs pgvector". https://www.pinecone.io/compare/pgvector/
26. "Top 10 Self-Hosted Vector Databases (2026): Selection Guide and Sizing Math". https://awesomeosai.com/self-hosted/vector-databases
27. Berges et al., "Memory Layers at Scale", arXiv 2412.09764. https://arxiv.org/html/2412.09764v2
28. Fang et al., "AlphaEdit: Null-Space Constrained Model Editing", arXiv 2410.02355. https://arxiv.org/html/2410.02355v3
29. "TamEdit: Trajectory-Aware Meta-Learning for Specificity-Preserving Continual Knowledge Editing", ACL 2026. https://aclanthology.org/2026.acl-long.979.pdf
30. Feng et al., "AIMMerging: Adaptive Iterative Model Merging Using Training Trajectories for Language Model Continual Learning", EMNLP 2025. https://arxiv.org/html/2509.17348v1
31. "Mechanistic Analysis of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning", arXiv 2601.18699. https://arxiv.org/html/2601.18699
32. Behrouz et al., "Nested Learning", NeurIPS 2025 conference paper. https://papers.nips.cc/paper_files/paper/2025/file/4309616aaed8e848009bc4a7ef73b493-Paper-Conference.pdf
33. smallhours19, "HOPE: Nested Learning in PyTorch" unofficial re-implementation. https://github.com/smallhours19/nested-learning-hope
34. "Continual Learning in Transition", arXiv 2608.06216. https://arxiv.org/html/2608.06216
35. "Memorizing Who, Knowing How: Benchmarking Personal and Procedural Memory", arXiv 2610.20022. https://arxiv.org/html/2610.20022
36. harishkotra, sleep-replication repository and results write-up. https://github.com/harishkotra/sleep-replication
37. mem0ai, memory-benchmarks evaluation suite repository. https://github.com/mem0ai/memory-benchmarks
38. "Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference", arXiv 2605.26099. https://arxiv.org/html/2605.26099
39. "SLoRA: Balancing Plasticity and Forgetting in Large Language Models for Continual Learning", ACL 2026. https://aclanthology.org/2026.acl-long.247.pdf
40. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs", arXiv 2305.14314. https://arxiv.org/html/2305.14314
41. "Does quantization affect models' performance on long-context tasks?", arXiv 2505.20276. https://arxiv.org/html/2505.20276
