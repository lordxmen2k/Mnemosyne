# Running Mnemosyne locally with a model

One GPU, one model, one file. This is the guide for running the system
conversationally on a machine with a 12 GB card.

Everything below is measured by `planner.py` and reproduced by `verify.py`.

---

## 1. The model

You need a small instruct model that fits in 12 GB with room for a KV cache.
Apache-2.0 or fully open, so the adapter you train stays usable.

| model | params | LoRA training VRAM | bf16 serving, 8k ctx | note |
|---|---|---|---|---|
| Qwen3-4B | 4B | 11.2 GB | 8.7 GB | tight on 12 GB; use a 3B or 1.7B if the card is shared |
| Qwen3-1.7B | 1.7B | 6.9 GB | 3.8 GB | the comfortable default |
| Qwen3-0.6B | 0.6B | 4.9 GB | 2.0 GB | smallest useful conversational base |
| SmolLM3-3B | 3B | ~9 GB | ~6 GB | publishes its data and recipe, so the whole pipeline is reproducible |

Measured from `planner.py`: training VRAM is weights plus gradients plus
optimizer state plus a 3 GB activation reserve and 0.7 GB of allocator
overhead. Serving VRAM is bf16 weights plus the KV cache at the given
context.

Do not pretrain the base. From scratch, a 0.8B model at Chinchilla's 20
tokens per parameter is 16B tokens, about **34 days** of continuous runtime on
that card, and 170 days at 100 tokens per parameter. A pretrained 0.8B is a
better base than anything you can train in a month.

## 2. Serve it

Any OpenAI-compatible endpoint works. llama.cpp is the simplest:

    llama-server -m Qwen3.1-4B-Q4_K_M.gguf --port 8080 --ctx-size 8192

vLLM if you have the weights and want throughput:

    vllm serve Qwen/Qwen3-1.7B --max-model-len 8192

Check the endpoint is alive:

    curl http://127.0.0.1:8080/v1/models

## 3. Talk to it

    python3 local_agent.py chat --base-url http://127.0.0.1:8080/v1 --model Qwen3.1-4B

Each turn does three things: it retrieves from the store using the
question-form surface, it asks the model for an answer with citations, and it
writes the turn back as an episode. The answer carries the unit ids it used,
so you can see when an answer came from memory and when it came from the
model's own knowledge.

No model server yet, and you want to see the wiring? Use the deterministic
stand-in:

    python3 local_agent.py chat --stub

    python3 local_agent.py chat --stub --once "what temperature do I roast at"

The stand-in answers from the retrieved context by token overlap. It proves
the plumbing and the store behave; it proves nothing about answer quality.

## 4. The nightly cycle

Three commands, in this order.

    # 1. distil the day's conversations into durable facts, with the questions
    #    each fact will be asked as
    python3 local_agent.py reflect

    # 2. consolidate what is eligible into an adapter, and gate it
    python3 local_agent.py consolidate

    # 3. if it was promoted, fit a real LoRA on the corpus it produced
    python3 train_adapter.py --corpus adapters/corpus-xxxxxxxx.jsonl \
        --base-model Qwen/Qwen3-1.7B --out adapters/

Step 1 writes facts that trace back to the raw turn, so they inherit the
user's trust and pass the poison screen. Step 2 holds out one question form
from every unit and keeps it as the probe, so the consolidation is measured
on a phrasing it never trained on. Step 2 writes the training corpus only
if every gate passes.

The gates, in one line each: **G1** did the consolidation add anything the
store could not already answer; **G2** did any previously passing memory
regress; **G3** did general capability move; **G4** does every training
example trace to a live unit; **G5** is every model-written example traced to
a raw source, with no unverified source in the corpus.

A consolidation that adds nothing is refused, and no adapter is registered.
That is the normal case when the store is already good, and it is the point.

Schedule it:

    17 3 * * *  cd /path/to/mnemosyne && python3 local_agent.py reflect >> logs/reflect.log 2>&1
    37 3 * * *  cd /path/to/mnemosyne && python3 local_agent.py consolidate >> logs/consolidate.log 2>&1

## 5. Cost, measured

| task | 0.8B | 1.7B | 4B |
|---|---|---|---|
| topic fine-tune, 60M train tokens | 3.07 h | 6.89 h | 13.95 h |
| nightly consolidation, 1000 users | 0.037 h | 0.037 h | 0.037 h |
| train-in versus retrieve breakeven | ~70 queries (your GPU) / ~920 (rented) | | |

The nightly consolidation is cheap because the expensive part is the
reflection pass, not the adapter fit. The expensive part of the whole system
is the crawl, and that is the part not implemented yet.

## 6. What is still a stand-in in this local version

| piece | now | production |
|---|---|---|
| encoder | hashing trick, lexical | a real embedding model, passed as `embed_fn=` |
| distiller | the model itself, over the transcript | the same, with a better prompt and a JSON schema it cannot escape |
| adapter | projection over the frozen encoder | LoRA on a frozen base, `train_adapter.py` |
| topic acquisition | not implemented | crawl, extract, comment-strip, poison-screen |

Two warnings the system prints for itself, both worth reading:

* a question form that shares no distinctive word with the fact it
  describes, which leaves a memory that exists and cannot be found;
* a unit that its own question forms cannot retrieve, which is the same
  failure measured the other way round.

## 7. The honest version of "I know kung fu"

In the film, Neo's download installs the knowledge and his body can already
execute it. Here the download is real and the execution is not: a model that
has been taught cooking recipes can answer questions about them without
retrieval and without context tokens, and it can do so at zero marginal
latency, which is the thing a retrieval system cannot do. What it cannot do
is cook, and what it will not do is learn anything the corpus did not contain.
The store is where the knowledge lives. The adapter is a compiled copy.

Apache-2.0.


---

## Conversation-only deployment

Two shapes. Neither trains a model to serve. Both are conversation-only: the
acquisition path stays switched off.

### Path A: a standalone assistant

    git clone https://github.com/lordxmen2k/Mnemosyne
    cd Mnemosyne

    # 1. a model server (any OpenAI-compatible endpoint)
    llama-server -m Qwen3.1-4B-Q4_K_M.gguf --port 8080 --ctx-size 8192

    # 2. in another shell: talk to it
    python3 local_agent.py chat --base-url http://127.0.0.1:8080/v1 --model Qwen3.1-4B

    # 3. nightly: distil the day's conversations into durable facts
    python3 local_agent.py reflect

    # 4. watch the store
    python3 local_agent.py status

    # 5. if the user asks for something to be forgotten
    python3 local_agent.py forget --once "the thing to forget"

Schedule step 3 with cron:

    17 3 * * *  cd /path/to/Mnemosyne && python3 local_agent.py reflect >> logs/reflect.log 2>&1

Step 2 handles everything at query time: retrieve from the store, put the
result in the prompt, answer with citations, write the turn back. Step 3 is one
model call per transcript, and it is inference, not training. No GPU is needed
for the memory system; only the model server has one.

Leave the consolidation command off until the consolidation rate justifies it.
It runs a nightly LoRA fit so the model can answer without retrieval, and it
refuses to promote an adapter that does not clear the gate.

### Path B: inside an application that already has a store

If you already keep conversations in Postgres with your own embedding model,
Mnemosyne is not a replacement. It is a set of contracts and a safety loop.

| Mnemosyne piece | take it? | why |
|---|---|---|
| bi-temporal validity and supersession | already yours | invalidate, never delete; the old row stays for history |
| reflection contract | yes | each durable fact carries a self-describing statement, a validity window, a source, and a provenance chain back to the transcript |
| the consolidation rate | yes | the one number that tells you whether retrieval is good enough, and later whether weight consolidation earned its place |
| the two memory self-checks | yes | a unit whose own question forms cannot retrieve it is a dead memory, and a question form built only from filler words is a question nobody will ask |
| erasure | yes | a hard delete with a tombstone, because a superseded fact is history and a forgotten fact is not |
| the consolidation loop and its five gates | when you want weight learning | the only part that needs a GPU |
| the question-form retrieval surface | measure first | if your facts are written in the user's own words, the content embedding already matches and the extra surface only dilutes the candidate space |

The reflection step is the one to add first, and it is one model call per
transcript against the model you already run. It produces facts that are
self-describing, so they index well by content, and it writes them with the
provenance that the gates need later.
