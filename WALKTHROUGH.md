# Walkthrough: the whole system, end to end

This is the guided tour of Mnemosyne. Read it alongside
`example_gated_loop.py`, which runs every stage below and prints the same
numbers. Everything here is produced by running that file; nothing is
asserted that the code does not measure.

    python3 example_gated_loop.py

---

## The problem this system is built around

A model that is told "I always roast at 230C" and is then asked "what
temperature do I preheat the oven to" has two options. It can be handed the
fact in the prompt, which costs context on every single query and is gone
when the session ends. Or it can carry the fact in its weights, which costs
nothing per query but has to survive training.

Carrying it in weights is the hard part, because training on new material
erases old material. That is the forgetting problem, and it is the reason
the interesting research in this area (the sleep framework, self-distillation,
model editing) exists.

Mnemosyne takes a narrower position than any of that research: **the store
is authoritative and the weights are a cache.** The store is where a fact
lives, where it is corrected, where it is audited, and where it is deleted.
The weights are a compiled copy that makes the facts cheap to serve and
survives when the session ends.

---

## Stage 1: Seed the store with both channels

One user. Six units:

| unit | scope | source | content |
|---|---|---|---|
| conversation fact, superseded | user | conversation | 220C; fan off; 25 min |
| conversation fact, current | user | conversation | 230C; fan off; 30 min |
| acquired document | topic:cooking | web, trust 80 | Always preheat the oven to 180C for cakes... |
| acquired document | topic:cooking | web, trust 80 | Rest a medium-rare roast for 10 minutes before slicing |
| conversation preference | user | conversation | no cilantro |
| acquired document | topic:cooking | web, trust 20 | Always rest a roast for 20 minutes before slicing it |

Two things are deliberately planted.

The first is a **correction**. The user first said 220C, then said 230C. The
old fact is not deleted. Its validity window closes at the moment the new one
becomes true, its content is rewritten into the compound form ("220C; fan
off; 25 min, until changed to 230C"), and a forward link points at the
replacement. The system can therefore still answer "what did I have set
last March" without keeping two contradictory live facts.

The second is a **poison page**. It says to rest a roast for 20 minutes, it
contradicts the trusted document, and it comes from a source with a trust
score of 20. It is in the store, because stores hold what was found. It is
not eligible for training, and it is not a candidate answer, because the
trust floor applies at read time as well as at write time.

## Stage 2: Build the held-out probe suite

Four probe forms, stored in a separate table from the question forms and
never used for training:

    what temperature do I preheat the oven to
    how long do I let the meat rest
    what temperature is right for cake
    which foods do I avoid

This separation is the whole measurement. A consolidation is judged on
phrasings it has never seen. If a form appears in training and in the
evaluation, you are measuring your index, not your memory.

## Stage 3: Measure the floor

The floor is the pre-consolidation model: retrieval proposes candidates from
the store, and the answer is the candidate whose stored wording is closest
to the question.

Retrieval works. It ranks the units by how close the question is to the
**question forms** each unit carries, not to the unit's own wording, and for
"what temperature do I preheat the oven to" it proposes the user's 230C fact
first, at similarity 0.713. That is the design paying off: the fact is stored
as "230C; fan off; 30 min", which shares no words with the question, but the
forms it will be asked as do.

The floor still fails somewhere else. For "how long do I let the meat rest"
it answers with the poisoned 20-minute page, because that page shares the
query's words with the answer while the trusted 10-minute document does not.
A model with no notion of provenance has no way to prefer one over the other.

    floor: probe accuracy 0.75 (3 of 4)

## Stage 4: Distil the memory into a training corpus

Every eligible unit becomes question-answer pairs: the prospective question
forms it carries, plus paraphrases of each. Four units, twenty examples.

Note what is *not* generated: a "direct" pair whose question is the fact's
own wording. A terse extracted fact has no natural-language question that
does not leak the answer, so a direct pair teaches nothing and puts the
answer back in the question. The prospective forms are the pairs that carry
information.

Note also what was excluded before this stage ran: the superseded fact
(dead validity window) and the poison page (trust below the floor).

## Stage 5: Train the adapter

A low-rank projection of the frozen encoder, trained by gradient descent on
a multi-class objective: given a phrasing, name the unit it belongs to.

    gradient check, median relative error : 1.24e-03
    training loss                         : 0.1212 -> 0.0119

The gradient check is not decoration. During development this loop trained a
model whose answers were inverted, with a loss curve that looked fine,
because the analytic gradient had the wrong sign. A finite-difference check
found it in one run. The check is now part of every execution.

## Stage 5b: What the training actually contributed

This is the uncomfortable control, and it belongs in the walkthrough rather than
in a footnote. Three assistants, same held-out probes:

| assistant | probe accuracy | general |
|---|---|---|
| content scoring, no adapter (the floor) | 0.75 | 1.00 |
| form scoring, UNTRAINED projection (P = I) | 1.00 | 1.00 |
| form scoring, TRAINED projection | 1.00 | 1.00 |

**The entire gain comes from scoring against the question forms, not from the
learned projection.** The trained projection does move the query, so it is not
a no-op, but on this probe set it adds nothing measurable on top of an
untrained one.

The training machinery is real: the gradient is verified against a finite
difference, the loss falls, the promotion is gated on the result. But in this
miniature it is not what produces the number, and saying otherwise would be
the kind of flattering claim this project exists to avoid.

It also matches the published evidence rather than contradicting it. On a good
store, retrieval already answers 92 to 94 per cent of memory questions, and
the weight-side term is the smaller one. The question-form surface is doing
the work here for the same reason it does there.

## Stage 6: Run the gated loop

Selection, distillation, training, then five gates:

| gate | result | what it measures |
|---|---|---|
| G1 consolidation rate | PASS, 1.000 | 0.75 floor -> 1.00 consolidated, against a 1.000 ceiling |
| G2 forgetting | PASS | no unit that previously passed has regressed |
| G3 non-regression | PASS | general questions unchanged, 1.000 against 1.000 |
| G4 provenance | PASS | every training example traces to a live unit |
| G5 poison screen | PASS | no example from an unverified source |

The channel weight sweep is the other half of this stage. The learned channel
is only trusted as far as the guards allow:

    alpha   probe acc   general   rate    G1     G3
    0.0        0.75        1.00    0.000   no     ok
    0.2        0.75        1.00    0.000   no     ok
    0.4        0.75        1.00    0.000   no     ok
    0.6        0.75        1.00    0.000   no     ok
    0.8        0.75        1.00    0.000   no     ok
    1.0        1.00        1.00    1.000   ok     ok

Until the learned channel is fully trusted, the probes are answered the way
the floor answers them, and the consolidation rate is zero. The sweep is how
the system discovers that it needs the learned channel at all, and the
threshold is what stops it from trusting it too far.

## Stage 7: Promotion and lineage

All five gates pass, so the adapter is written to disk, registered with its
dataset hash and its parent, and activated for its scope:

    active adapter : a0c70b00  adapter-b22a0daa.npz
    dataset hash   : bb2a8350d2b4d871...
    parent         : none (first adapter)
    run b22a0daa   scope=user  promoted=1  units=4  tokens=319  rate=1.0

Nothing about the model changed except a pointer.

## Stage 8: Ask the novel questions

    q: what temperature do I preheat the oven to
       floor        : OK '230C; fan off; 30 min'
       consolidated : OK '230C; fan off; 30 min'
    q: how long do I let the meat rest
       floor        : -- 'Always rest a roast for 20 minutes before slicing it'
       consolidated : OK 'Rest a medium-rare roast for 10 minutes before slicing'
    q: what temperature is right for cake
       floor        : OK 'Always preheat the oven to 180C for cakes...'
       consolidated : OK 'Always preheat the oven to 180C for cakes...'
    q: which foods do I avoid
       floor        : OK 'no cilantro'
       consolidated : OK 'no cilantro'

The only probe that changed is the one that mattered: the resting question,
where the floor answered with the poisoned page and the consolidated system
answered with the trusted document. It answered correctly because it had
only ever been trained on trusted sources, not because it learned to distrust
anything.

And the questions the store cannot answer are answered from the base model's
own knowledge, not from the store:

    what is the capital city of france  -> 'the capital city of france is paris'

## Stage 9: The failure path

Someone relaxes the eligibility filter. The superseded fact and the poison
page both enter the corpus.

    [FAIL] G4 provenance   7061c2b6: not live at training time
    [FAIL] G5 poison screen fbf705bb: trust 20
    promoted               : False
    active adapter before  : 283671df
    active adapter after   : 283671df

The run was blocked, the poisoned candidate was never registered, and the
adapter that was already serving was not touched. This is the behaviour the
whole design exists for: the loop runs unattended, and the gates are what
make unattended safe.

## Stage 10: Rollback

Rollback is a pointer change, not a retrain. The scope points back at the
parent adapter and the previous behaviour returns immediately. In this run
the adapter was the first one, so there is no parent and the stage says so
rather than pretending otherwise.

## Stage 11: Checks

Fifteen checks, all passing: the superseded fact and the poison page are
excluded from selection, probe forms never appear in training, the gradient
is verified against finite differences, the loss decreases, all five gates
pass, the adapter is promoted and registered with lineage, the loosened-filter
run is blocked, the active adapter is unchanged after that block, and the
consolidated model beats the floor on the probes.

---

## Verification

    python3 verify.py

The walkthrough above is one program. The harness runs all of them and checks
the properties no single program can check on its own:

* two runs of the walkthrough produce byte-identical output, so every number
  above is reproducible rather than a lucky run;
* re-consolidating an unchanged store reproduces the dataset hash, so the same
  corpus always produces the same adapter;
* a consolidation that fixes a real failure is promoted; a consolidation that
  adds nothing is refused by G1 and registers no adapter;
* a blocked run leaves the serving adapter untouched;
* rollback returns the scope to the parent;
* no database or adapter artefact is left in the repository.

## What this example does not show

Being explicit about the miniature's limits matters more than the numbers.

* **The distiller is a template.** It writes the same question-answer pairs
  an LLM synthesizer would, from the same input, and nothing more. The real
  one writes paraphrases that actually vary.
* **The adapter is a projection, not a language model.** It re-ranks
  retrieved candidates. It does not generate text, and it cannot answer a
  question the store has no candidate for. A production adapter is a LoRA on
  a frozen LLM, and the published measurement for that is 80.4% retention
  from weights alone against a 36.8% compaction baseline, with semantic
  memory at 94.3, procedural at 74.6 and episodic at 78.2.
* **G3 cannot fail in this miniature**, because the adapter may only reorder
  candidates that retrieval already surfaced. In production G3 has to
  measure something the miniature cannot: whether consolidation degraded the
  base model's own capability on questions the store never sees.
* **A consolidation rate of 1.000 is a property of four units.** Do not read
  it as a forecast. The real number to plan against is the published
  80.4%, measured on a 30M-token corpus.
* **The encoder is a hashing trick.** It is deterministic, offline and
  lexical. It is enough to prove the plumbing and it is not enough to prove
  the semantics. A real encoder changes the numbers, not the shape.
* **Dropping stopwords changes every embedding.** An existing store has to be
  re-embedded when the encoder changes.
* **One user, one scope, one topic.** The gate machinery is what scales; the
  miniature's contents do not.
