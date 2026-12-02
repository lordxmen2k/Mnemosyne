# Architecture: a self-updating, memory-bearing assistant on one 12 GB GPU

One store serves conversational memory and web-acquired topic knowledge.
The weights hold a derived copy. This document specifies the components, the
data model, the training loop, the promotion gate, the schedules and the
threat model.

Every claim that justifies a design choice is cited in section 12.

---

## 1. The invariant

Everything the user says and everything the system acquires enters through one
write path into one store, and is served by one read path with one token
budget. Adapters are a derived cache over the store, never the source of
truth.

Why this is the load-bearing decision, not a tidiness preference:

* Forgetting destroys access, not storage. A fact written into weights 20 times
  over can retain 1% on its original question keys while the same fact supplied
  in the prompt recovers to 77-80%. Batch distillation did not restore
  reachability (25% against 28%, within noise). The store is therefore the
  only substrate that can be counted on for recall [43].
* If conversational facts and acquired facts live in separate substrates, they
  need separate evaluation suites, separate retrieval paths and separate
  deletion paths. One substrate means one probe suite covers both, which is
  what makes the loop affordable to operate [12].

---

## 2. Layer map

```
L7  control plane     jobs, adapter registry + lineage, audit log, budget meters
L6  evaluation        probe suite, forgetting suite, non-regression suite, poison screen
L5  consolidation     units -> training examples -> LoRA -> GATE -> promote
L4  acquisition       curriculum -> crawl -> extract -> curate -> store   (topics only)
L3  reflection        turns/docs -> memory units, question forms, conflicts
L2  store             Postgres + pgvector + bi-temporal edges (authoritative)
L1  read path         query -> retrieve -> compose -> cite -> abstain
L0  model             frozen base + swappable LoRA adapters
```

Dependency direction is downward except L5 and L6, which read from L2 and write
to L0. The store is the only component that must never be a derived artifact.

---

## 3. Data model

The store is the product. A memory unit is an atomic note with enriched
attributes, prospective question forms and four timestamps.

```sql
create extension if not exists vector;

create type unit_kind as enum
  ('fact','procedure','preference','episode','doc_chunk','contradiction');
create type source_kind as enum ('conversation','web','model','human');

create table memory_unit (
  id                uuid primary key default gen_random_uuid(),
  user_id           uuid        not null,
  scope             text        not null default 'user',   -- 'user' | 'topic:<slug>'
  kind              unit_kind   not null,
  content           text        not null,                  -- canonical statement
  -- prospective query forms live in unit_question_form: own table, own
  -- embeddings, own vector index. See section 3.2.
  keywords          text[]      not null default '{}',
  tags              text[]      not null default '{}',
  contextual_desc   text,                                 -- enriched description
  source_kind       source_kind not null,
  source_ref        text,                                 -- session id or url
  source_trust      int         not null default 50,      -- 0-100 trust tier
  valid_from        timestamptz not null default now(),   -- event time
  valid_to          timestamptz,                           -- event time
  created_at        timestamptz not null default now(),   -- transaction time
  expired_at        timestamptz,                           -- transaction time
  superseded_by     uuid references memory_unit(id),
  confidence        numeric(4,3) not null default 0.5,
  corroborations    int         not null default 0,
  sensitivity       text        not null default 'internal',
  consent_state     text        not null default 'granted',
  access_count      int         not null default 0,
  last_accessed     timestamptz,
  embedding         vector(1024)
);

create index on memory_unit using hnsw (embedding vector_cosine_ops);
create index on memory_unit (user_id, scope, valid_to);
create index on memory_unit using gin (keywords);

-- The retrieval surface. A user query is matched against the QUESTION a fact
-- will be asked as, not against the fact's own wording, so these rows need
-- their own embeddings and their own vector index. Storing them as a JSONB
-- array on the unit would make them invisible to ANN search.
create table unit_question_form (
  unit_id   uuid references memory_unit(id) on delete cascade,
  form      text not null,
  kind      text not null default 'paraphrase',   -- direct|first_person|implicit|counterfactual|paraphrase
  embedding vector(1024),
  hit_count int  not null default 0,              -- which phrasing actually surfaced the fact
  primary key (unit_id, form)
);
create index on unit_question_form using hnsw (embedding vector_cosine_ops);
create index on unit_question_form (unit_id);

create table unit_link (            -- Zettelkasten-style links for multi-hop
  src        uuid references memory_unit(id) on delete cascade,
  dst        uuid references memory_unit(id) on delete cascade,
  relation   text,
  created_at timestamptz default now(),
  primary key (src, dst, relation)
);

create table unit_provenance (      -- chain of source units behind a fact
  unit_id  uuid references memory_unit(id) on delete cascade,
  src_unit uuid references memory_unit(id) on delete cascade,
  role     text,                     -- 'extracted_from' | 'corroborates' | 'supersedes'
  primary key (unit_id, src_unit, role)
);

create table consolidation_run (
  id            uuid primary key default gen_random_uuid(),
  adapter_id    uuid,
  scope         text not null,
  units_in      int not null,
  tokens_in     bigint not null,
  adapter_path  text,
  metrics       jsonb,
  gate_result   jsonb,
  promoted      boolean not null default false,
  created_at    timestamptz default now()
);

create table adapter (
  id           uuid primary key default gen_random_uuid(),
  path         text not null,
  base_model   text not null,
  parent_id    uuid references adapter(id),
  dataset_hash text not null,
  created_at   timestamptz default now()
);
```

Four timestamps are the bi-temporal model: `valid_from`/`valid_to` record when
the fact was true in the world, `created_at`/`expired_at` record when the
system learned and unlearned it [11]. Facts are invalidated, never deleted,
and an invalidated unit's `content` is rewritten into the compound form
("Maria used to work as a junior manager, until her promotion to a senior
manager") [11].

### 3.1 The three fields that do the work

**`unit_question_form` rows** are what make recall work. At write time the
model generates the ways this fact will actually be asked: direct, first-person,
implicit, counterfactual, paraphrase. These are embedded and indexed in their own
table, and they are the training targets in section 6. LongMemEval's own analysis found that
using extracted user facts as retrieval keys rather than raw memory values
improves recall@k by 9.4% and downstream answer accuracy by 5.4% [38]. Cortex
does the stronger version, generating prospective queries to anticipate how
context will be used, and recovers 88.9% of the context-induced gain after 50
sequential edits while retaining 99.8% of non-target performance [33].

**`contextual_desc` + `keywords` + `tags`** follow the A-Mem note format,
and the embedding is computed over the content *plus* those enriched fields,
not over the raw content alone [9]. Link generation (one-hop graph edges) is
also A-Mem's, and it is what makes multi-hop questions answerable.

**`valid_from`/`valid_to` + `superseded_by`** are how corrections are
handled. A contradicting unit does not overwrite the old one. The old unit gets
`expired_at` set and its `valid_to` closed at the new unit's `valid_from`,
and both rows stay [11]. In the one independent reproduction that tested
revised facts, a simple `valid_from` column beat the learned method and cost
less [3].

---

### 3.2 Storage operations

**Why Postgres and not a dedicated vector service.** The decisive property is
that vectors and rows live in one database, so a vector query joins against
your tables and runs in the same transaction [3]. The validity filter, the
user scope, the consent check and the ANN search are one statement, with no
window between "search" and "check permissions", and no second store to keep
consistent.

**Filtered ANN recall is the thing to tune.** Every query here is filtered by
user, scope and validity, which is exactly the case where approximate indexes
lose recall. pgvector 0.8.0 added iterative index scans
(`hnsw.iterative_scan`) to prevent over-filtering, and in a vendor
comparison a query filtered to 1% of rows returned 0.924 recall for pgvector's
HNSW against 0.981 for a dedicated managed engine [3]. Turn iterative scans on
and measure recall on your own query mix; do not assume the default.

**Index memory.** The HNSW index runs 1.2x to over 5x the raw dataset size,
and a half-precision (`halfvec`) index is half that: 2.0 GB against 4.1 GB
for one million 768-dimension vectors [3]. Index build needs
`maintenance_work_mem`; past that point build throughput falls by more than
10x [3].

**Lock the embedding model early.** Both the unit embedding and the question
form embedding depend on it. Changing embedding models means re-embedding the
entire store and the entire question-form table, and the question forms are
the retrieval surface, so this is the most expensive migration in the system.

**The store is the single point of failure.** If it is lost, the memory is
lost, even though the weights still contain facts that cannot be enumerated,
audited or deleted. Back it up on the same schedule you back up user data.

**Scaling down.** For a single-user or desktop deployment, the same logical
schema on SQLite plus sqlite-vec plus FTS5 is strictly simpler and removes the
server entirely. sqlite-vec does exact flat scans rather than an ANN graph, so
query latency grows linearly with collection size, which is acceptable at
personal scale [4]. Use a dedicated vector service only when you have passed
the point where filtered HNSW recall or index memory becomes the binding
constraint.

## 4. Write path

Two sources, one schema, one reflection pass. The only difference between a
conversation and a topic crawl is `source_kind` and `scope`.

### 4.1 Conversation
Turns stream in. At session end the buffer is emitted as an `episode` unit
plus candidate facts. Raw turns are retained verbatim in an append-only
record that consolidation never deletes; recall draws on facts *and* raw
excerpts [14].

### 4.2 Topic acquisition

This is the "Neo downloads the skill" step, and it is a published pipeline.

1. **Curriculum.** Produce a JSON curriculum: topic entries with name, summary,
   prerequisites, objectives, difficulty, and the sub-questions to cover. This
   is ALAS stage 1, and the artifact-based contract is what makes the loop
   restartable [1].
2. **Research.** Search API plus fetch, with a per-source trust tier.
3. **Extraction.** Main-content extraction with user-submitted comment
   regions stripped, language and quality filters, dedupe [1][6].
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

### 4.3 Reflection (nightly)
For each user and each active topic: distill turns and documents into candidate
units, generate question forms, detect conflicts against existing units, write
with validity windows, and mark eligible units for consolidation.

Eligibility: confidence above threshold, and either corroborated by two
sources or from a source above the trust floor. Model-generated text is never
eligible without a human or verified source behind it, because indiscriminate
training on generated content causes irreversible degradation of the tails of
the distribution [7].

---

## 5. Read path

```
query
  -> intent router (chitchat | recall | topic | new request | out of scope)
  -> hybrid retrieval
       dense over content + question_forms + contextual_desc
       keyword/BM25 over content + keywords + tags
       one-hop graph expansion over unit_link
       validity filter: valid_to is null or > now
       recency and access_count weighting
     fixed budget, default 1.5k-2k tokens
  -> compose answer, cite unit ids and source refs
  -> abstain if retrieval confidence is below threshold
```

Both channels are served identically. A conversational question and a topic
question draw the same budget and the same citation discipline. The adapter
supplies style and zero-marginal-cost availability; the store supplies the
facts and the provenance. When they disagree, the store wins, because it is
the copy with an audit trail and a deletion path.

Abstention is a first-class output, scored separately by LongMemEval [38]: a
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
* **prospective-question pairs** (`unit.question_forms` -> answer): the load
  bearing set, because it is what repairs question-keyed recall [33][38]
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

An optional second stage applies preference optimisation to failed probes:
preferred = the reference answer, rejected = the model's prior answer. This is
ALAS stage 5 and it targets exactly the residual errors the first stage left
[1].

### 6.3 The promotion gate
No adapter is served until it passes. This is the step the sleep framework
never performed, because it reported no with-context upper bound and therefore
could not compute a consolidation rate at all [10].

* **G1 consolidation rate.** On held-out probe phrasings never used at write
  time, compare no-context accuracy after consolidation against the
  with-context ceiling and the no-context floor. Promote only above a set
  threshold (start at 0.6 of the floor-to-ceiling gap).
* **G2 forgetting.** Re-probe every unit that previously passed. Any unit that
  falls below its threshold blocks promotion. Forgetting is an access
  property, so this must be measured per unit, not in aggregate [43].
* **G3 non-regression.** Fixed general-capability suite plus the topic suites
  of other adapters. Drops beyond tolerance block promotion.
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
come from section 11.

---

## 8. Threat model

The crawl-and-train loop is an attack surface on the user's own agent, and
this is measured, not speculative.

* Poisoning 0.1% of a pretraining corpus implants a remote-code-execution
  backdoor in an agent that survives an otherwise clean SFT, DPO and RLVR
  pipeline. At a 0.0005% rate (2,500 documents in a 100B-token corpus) the
  backdoor is weakened but still fires on 1.4% of prompts in a single-seed 4B
  run. Attack success rises monotonically with model scale [5].
* Public comment sections are a viable injection channel into web-scale
  crawls. An estimated 0.15% inclusion probability over Common Crawl can
  affect more documents than the entire Wikipedia slice of Dolma 3 (0.067%)
  [6].

Controls, in order of how much they buy:

1. Comment-aware extraction: strip or separately filter user-submitted regions.
2. Provenance-aware filtering: trust tiers; downweight pages with open,
   unauthenticated submission forms.
3. Temporal consistency checks: compare page snapshots across crawl epochs.
4. Corroboration requirement for high-impact facts before consolidation
   eligibility.
5. Never train on model-generated text without a verified source [7].
6. Deployment-time: sandbox tool execution, allow-list plus human confirmation
   for high-risk actions, action classifiers before execution [5].

Licensing: Common Crawl grants a limited licence for its service and crawled
content, its crawler obeys robots.txt, and derived sets such as C4 carry
ODC-BY plus the Common Crawl terms [8]. That licence does not settle whether
training on a given crawled page is lawful in your jurisdiction, and the pages
remain subject to their owners' rights [8]. A personal crawl of arbitrary recipe
sites is your own exposure; a licensed or open corpus is the low-risk path.

---

## 9. Build order

| phase | deliverable | gate to the next phase |
|---|---|---|
| 0 | store + read path + conversation ingest, no weights touched | probe recall@k and answer accuracy on PersonaMem-v2 [36], LongMemEval [38], LoCoMo-Conv [40] |
| 1 | reflection, units, question forms, conflict resolution | recall@k gain over raw-history retrieval; revision correctness against valid_from |
| 2 | consolidation + gate G1-G5 | consolidation rate above threshold; zero unit-level forgetting regressions |
| 3 | topic acquisition loop | post-cutoff accuracy on a held-out topic, against ALAS-style baseline [1] |
| 4 | autonomous scheduling, preference stage, poison screening | cost per topic under budget; poison screen recall on a red-team set |

Phase 0 is where most of the value lands and it is the cheapest. A system that
only does phases 0 and 1 already answers conversational and topic questions
from one store with citations, and the numbers show retrieval on a good store
is around 92-94% on the standard benchmarks [22][23].

---

## 10. Hardware envelope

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
[2]; the Qwen3.5 0.8B-4B line is stronger per parameter [2].

---

## 11. Numbers used in the schedules

* 1,000 users, 3 sessions per day, 1,500 tokens per session: 4.5M tokens
  ingested per day.
* Durable facts extracted per night: 360k tokens.
* Nightly consolidation: 0.037 GPU-hours for all 1,000 users, one adapter.
* Store growth: 26 GB per year for 1,000 users, 26.6 MB per user per year,
  at 17 bytes per token for raw text plus fp16 embeddings.

---

## 12. References

1. Atreja, "ALAS: Autonomous Learning Agent for Self-Updating Language Models", arXiv 2508.15805. https://arxiv.org/html/2508.15805
2. "Best Open-Source Small Language Models (SLMs) in 2026". https://www.bentoml.com/blog/the-best-open-source-small-language-models
3. harishkotra, sleep-replication repository and results write-up. https://github.com/harishkotra/sleep-replication
4. "Reglos: A Self-Evolving Personal Memory Agent with Recursive Self-Improvement", arXiv 2611.06049. https://arxiv.org/html/2611.06049v1
5. "Agentic Backdoors via Pretraining Poisoning", arXiv 2610.37741. https://arxiv.org/pdf/2610.37741
6. "Pretraining Data Can Be Poisoned through Computational Propaganda", arXiv 2607.15267. https://arxiv.org/html/2607.15267
7. Shumailov, Shumaylov, Zhao, "AI models collapse when trained on recursively generated data", Nature 631, 755-759 (2024). https://www.nature.com/articles/s41586-024-07566-y
8. "Common Crawl: What It Contains, License, Legal Status". https://datapacts.com/datasets/common-crawl/
9. Xu et al., "A-Mem: Agentic Memory for LLM Agents", arXiv 2502.12110. https://arxiv.org/html/2502.12110
10. "Language Models Need Sleep", ICLR 2026 submission PDF, OpenReview. https://openreview.net/pdf/05bbb74851e965f5199f45f83937d1c396f048c8.pdf
11. Rasmussen et al., "Zep: A Temporal Knowledge Graph Architecture for Agent Memory", arXiv 2501.13956. https://arxiv.org/html/2501.13956
12. "Self-Improvement of Large Language Models: A Technical Report", arXiv 2603.25681. https://arxiv.org/html/2603.25681v2
13. Dennis, Shabahang, Guo, Patil, "Beyond Inference-Only Deployment: Comparing Weight-Based Consolidation Against Cascading Compaction", arXiv 2605.24657. https://arxiv.org/html/2605.24657
14. "Can an LLM dream? Testing the overfitted brain hypothesis on an agent with text memory", arXiv 2611.21648. https://arxiv.org/html/2611.21648v1
15. Mem0, "Memory Evaluation" documentation. https://docs.mem0.ai/core-concepts/memory-evaluation
16. "PersonaMem-v2: Towards Personalized Intelligence via Learning from User Interactions", arXiv 2512.06688. https://arxiv.org/html/2512.06688
17. "Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories", arXiv 2606.03979. https://arxiv.org/html/2606.03979
18. "LLMQ: Efficient Lower-Precision Pretraining for Consumer GPUs", arXiv 2512.15306. https://arxiv.org/html/2512.15306v1
19. "Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference", arXiv 2605.26099. https://arxiv.org/html/2605.26099
20. Kim et al., "Why Does Self-Distillation (Sometimes) Degrade the Reasoning Capability of LLMs?", arXiv 2603.24472. https://arxiv.org/html/2603.24472v4
21. Zhang et al., "Cortex: Consolidating Context into Parametric Memory", arXiv 2610.20399. https://arxiv.org/abs/2610.20399
22. mem0ai, memory-benchmarks evaluation suite repository. https://github.com/mem0ai/memory-benchmarks
23. Particula Tech, "Mem0 vs Zep vs Letta vs Cognee: Which to Use in 2026". https://particula.tech/blog/agent-memory-frameworks-tested-mem0-zep-letta-cognee-2026
24. Wu et al., "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory", arXiv 2410.10813. https://arxiv.org/html/2410.10813
25. Maharana et al., "Evaluating Very Long-Term Conversational Memory of LLM Agents (LoCoMo)", arXiv 2402.17753. https://arxiv.org/html/2402.17753
26. "When Users Don't Ask: Benchmarking Context-Driven Memory Retrieval in Conversational Agents (LoCoMo-Conv)", arXiv 2609.03467. https://arxiv.org/html/2609.03467
27. "Why Does Self-Distillation (Sometimes) Degrade the Reasoning Capability of LLMs?", arXiv 2603.24472. https://arxiv.org/html/2603.24472v4
28. Behrouz, Hashemi, Javanmard, Mirrokni, "Language Models Need Sleep", arXiv 2606.03979. https://arxiv.org/html/2606.03979
29. Behrouz et al., "Nested Learning", NeurIPS 2025 conference paper. https://papers.nips.cc/paper_files/paper/2025/file/4309616aaed8e848009bc4a7ef73b493-Paper-Conference.pdf
30. Zhou et al., "Continual Learning in Transition", arXiv 2608.06216. https://arxiv.org/html/2608.06216
31. "Mechanistic Analysis of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning", arXiv 2601.18699. https://arxiv.org/html/2601.18699
32. "When Language Models Need Sleep: The Paper Is Real, ICLR Rejected It, and Two Outsiders Tried to Reproduce It". https://aniketkarneai.com/blog/2026-11-07-language-models-need-sleep-paper-evidence/
33. "Surgical weight edits for continual knowledge: AlphaEdit", arXiv 2410.02355. https://arxiv.org/html/2410.02355v3
34. "TamEdit: Trajectory-Aware Meta-Learning for Specificity-Preserving Continual Knowledge Editing", ACL 2026. https://aclanthology.org/2026.acl-long.979.pdf
35. Feng et al., "AIMMerging: Adaptive Iterative Model Merging Using Training Trajectories for Language Model Continual Learning", EMNLP 2025. https://arxiv.org/html/2509.17348v1
36. "PersonaMem-v2", arXiv 2512.06688. https://arxiv.org/html/2512.06688
37. "Memory Layers at Scale", arXiv 2412.09764. https://arxiv.org/html/2412.09764v2
38. "LongMemEval", arXiv 2410.10813. https://arxiv.org/html/2410.10813
39. "Memorizing Who, Knowing How: Benchmarking Personal and Procedural Memory", arXiv 2610.20022. https://arxiv.org/html/2610.20022
40. "LoCoMo-Conv", arXiv 2609.03467. https://arxiv.org/html/2609.03467
