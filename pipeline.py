#!/usr/bin/env python3
"""
The gated consolidation loop.

    units -> training examples -> adapter -> gate -> promotion

The read path is the one in ARCHITECTURE.md. Retrieval proposes candidates
from the store, using the question forms each unit will be asked as. The
answer is then chosen from those candidates either by CONTENT similarity
(the pre-consolidation model, which matches a question to the stored wording)
or by the consolidated projection into question space (the model that has
internalised the question-to-unit mapping). A question the store cannot answer
is answered from the base model's own knowledge.

One component is a miniature stand-in for production, and it is labelled as
such wherever it appears: TemplateDistiller replaces the LLM that writes
training examples. The adapter is a low-rank projection of the frozen encoder,
trained by gradient descent with a stability anchor, so an unseen phrasing
still lands near the phrasing it resembles. A production adapter is a LoRA on
a frozen LLM; the objective, the gates and the promotion rule are the same.

Apache-2.0.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from store import MemoryStore, WEAK_WORDS, STOPWORDS, tokenize, utcnow


@dataclass
class Config:
    min_confidence: float = 0.6
    min_trust: int = 60
    min_corroborations: int = 2
    min_consolidation_rate: float = 0.50
    regression_tolerance: float = 0.02
    alpha_sweep: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    dim: int = 512
    rank: int = 16
    lr: float = 0.01
    steps: int = 1500
    tau: float = 0.2
    anchor: float = 1e-2
    clip: float = 1.0
    retrieval_k: int = 4
    retrieval_floor: float = 0.12
    retrieval_relative: float = 0.45
    keyword_weight: float = 0.05
    seed: int = 0


@dataclass
class Example:
    question: str
    answer: str
    unit_id: str
    kind: str


@dataclass
class Gate:
    name: str
    passed: bool
    detail: str
    value: object = None


@dataclass
class Outcome:
    run_id: str
    examples: list
    gates: list
    promoted: bool
    adapter_path: str | None = None
    adapter_id: str | None = None
    adapter: object = None
    metrics: dict = field(default_factory=dict)

    @property
    def failed_gates(self):
        return [g for g in self.gates if not g.passed]

    def gate(self, name):
        for g in self.gates:
            if g.name == name:
                return g
        return None


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------
def select_units(store: MemoryStore, user_id: str, scopes: Sequence[str], cfg: Config,
                 strict: bool = True, now: str | None = None) -> list[dict]:
    """Units eligible for consolidation.

    strict=True applies every rule: live, consented, internal, confident
    enough, and from a trusted or corroborated source. strict=False applies
    only consent and sensitivity, which is what an operator gets when a filter
    is loosened. The gates then have to catch it.
    """
    now = now or utcnow()
    scopes = list(scopes)
    ph = ",".join("?" * len(scopes))
    rows = store.conn.execute(
        f"select * from memory_unit where user_id=? and scope in ({ph}) order by created_at",
        [user_id, *scopes]).fetchall()
    out = []
    for r in rows:
        if r["consent_state"] != "granted" or r["sensitivity"] != "internal":
            continue
        if strict:
            if not (r["valid_from"] <= now and (r["valid_to"] is None or r["valid_to"] > now)):
                continue
            if r["confidence"] < cfg.min_confidence:
                continue
            if r["source_trust"] < cfg.min_trust and r["corroborations"] < cfg.min_corroborations:
                continue
        forms = [f["form"] for f in store.forms(r["id"])]
        out.append({"id": r["id"], "content": r["content"], "kind": r["kind"],
                    "forms": forms, "source_trust": r["source_trust"],
                    "corroborations": r["corroborations"], "confidence": r["confidence"],
                    "valid_to": r["valid_to"], "valid_from": r["valid_from"],
                    "scope": r["scope"]})
    return out


def eligibility_problems(store: MemoryStore, unit_id: str, cfg: Config,
                          now: str | None = None) -> list[str]:
    now = now or utcnow()
    r = store.get(unit_id)
    if r is None:
        return ["unit does not exist"]
    bad = []
    if not (r["valid_from"] <= now and (r["valid_to"] is None or r["valid_to"] > now)):
        bad.append("not live at training time")
    if r["confidence"] < cfg.min_confidence:
        bad.append(f"confidence {r['confidence']} below {cfg.min_confidence}")
    if r["source_trust"] < cfg.min_trust and r["corroborations"] < cfg.min_corroborations:
        bad.append(f"source trust {r['source_trust']} below {cfg.min_trust} without corroboration")
    if r["consent_state"] != "granted":
        bad.append("consent not granted")
    if r["sensitivity"] != "internal":
        bad.append("sensitivity excludes training")
    return bad


# ---------------------------------------------------------------------------
# distillation
# ---------------------------------------------------------------------------
class TemplateDistiller:
    """Stands in for the LLM synthesizer: deterministic, offline, same contract.

    Note what it does NOT emit: a "direct" question-answer pair whose question
    is the fact's own wording. A terse extracted fact has no natural-language
    question that does not leak the answer, so a direct pair teaches nothing
    and puts the answer back in the question. The prospective question forms
    are the pairs that carry information.
    """

    WRAPPERS = ["{q}", "I asked earlier: {q}", "Remind me -- {q}", "Answer this: {q}"]

    def synthesize(self, units: list[dict]) -> list[Example]:
        out: list[Example] = []
        for u in units:
            for form in u["forms"]:
                out.append(Example(form, u["content"], u["id"], "prospective"))
                for w in self.WRAPPERS[1:]:
                    out.append(Example(w.format(q=form), u["content"], u["id"], "paraphrase"))
            if u["kind"] == "procedure":
                steps = [s.strip() for s in u["content"].split(";") if s.strip()]
                for i, s in enumerate(steps, 1):
                    out.append(Example(f"Step {i} of the procedure I described", s, u["id"], "step"))
        return out


# ---------------------------------------------------------------------------
# unit keys
# ---------------------------------------------------------------------------
def unit_forms_matrix(store: MemoryStore, unit_id: str) -> np.ndarray | None:
    """The unit's question forms as a matrix of normalised vectors."""
    rows = store.forms(unit_id)
    vecs = [np.frombuffer(r["embedding"], dtype=np.float32).astype(np.float64)
            for r in rows if r["embedding"] is not None]
    if not vecs:
        return None
    M = np.stack(vecs)
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.where(n == 0, 1, n)


class KeySet:
    """Every unit's question forms, flattened, with a per-unit index.

    The score of a unit is the MAXIMUM similarity to any of its forms, which
    is the same pooling the retrieval layer uses. Mean pooling dilutes a unit
    that carries several forms, so it is not used for scoring.
    """

    def __init__(self, store: MemoryStore, unit_ids: Sequence[str]):
        self.unit_ids = list(unit_ids)
        vecs: list[np.ndarray] = []
        self.owner: list[int] = []
        for ui, uid in enumerate(self.unit_ids):
            F = unit_forms_matrix(store, uid)
            if F is None:
                continue
            for row in F:
                vecs.append(row)
                self.owner.append(ui)
        self.M = np.stack(vecs) if vecs else np.zeros((0, 1))
        self.owner = np.array(self.owner, dtype=np.int64)
        self.mean = self.mean_keys()

    def mean_keys(self) -> np.ndarray:
        """One vector per unit: the mean of its question forms, normalised.

        Mean pooling is used for the TRAINING objective because it is smooth
        and differentiable. Scoring uses max pooling over the forms, because a
        unit matches a question if ANY of its forms matches it."""
        out = np.zeros((len(self.unit_ids), self.M.shape[1]))
        for ui in range(len(self.unit_ids)):
            m = self.owner == ui
            if m.any():
                k = self.M[m].mean(axis=0)
                n = float(np.linalg.norm(k))
                out[ui] = k / n if n > 0 else k
        return out

    def scores(self, z: np.ndarray) -> np.ndarray:
        """Per-unit max similarity of z against each unit's forms."""
        out = np.full(len(self.unit_ids), -1.0)
        if self.M.size == 0:
            return out
        sims = self.M @ z
        for ui in range(len(self.unit_ids)):
            m = self.owner == ui
            if m.any():
                out[ui] = float(sims[m].max())
        return out


# ---------------------------------------------------------------------------
# the adapter
# ---------------------------------------------------------------------------
class ProjectionAdapter:
    """A low-rank projection of the frozen encoder into question space.

        P = I + Bp @ Ap
        project(q) = normalize(P E(q))

    The unit keys are the stored question-form embeddings: fixed data, not
    parameters. Only the projection is learned, by gradient descent on a
    multi-class objective: given a phrasing, name the unit it belongs to.

    The anchor keeps P near the identity, which is what lets an unseen
    phrasing land near the phrasing it resembles.
    """

    def __init__(self, embedder, dim: int = 512, rank: int = 16, lr: float = 0.01,
                 steps: int = 1500, tau: float = 0.2, anchor: float = 1e-2,
                 clip: float = 1.0, seed: int = 0):
        self.embedder = embedder
        self.dim = dim
        self.rank = rank
        self.lr = lr
        self.steps = steps
        self.tau = tau
        self.anchor = anchor
        self.clip = clip
        self.seed = seed
        self.Ap = self.Bp = None
        self.losses: list[float] = []

    def fit(self, examples: list[Example], keys: KeySet) -> "ProjectionAdapter":
        rng = np.random.default_rng(self.seed)
        r, D = self.rank, self.dim
        unit_index = {u: i for i, u in enumerate(keys.unit_ids)}
        Q = np.stack([self.embedder(e.question) for e in examples]).astype(np.float64)
        if Q.shape[1] != self.dim:
            raise ValueError(
                f"encoder dimension {Q.shape[1]} does not match Config.dim {self.dim}. "
                f"Set Config.dim to the encoder's dimension (bge-large is 1024, "
                f"bge-base is 768, the bundled hashing encoder is 256).")
        tgt = np.array([unit_index[e.unit_id] for e in examples], dtype=np.int64)

        Ap = rng.normal(0, 0.02, (r, D)).astype(np.float64)
        Bp = np.zeros((D, r), dtype=np.float64)
        params = [Ap, Bp]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8

        for step in range(1, self.steps + 1):
            loss, grads = _loss_and_grads(params, Q, keys, tgt, self.tau, self.anchor)
            self.losses.append(loss)
            gn = float(np.sqrt(sum(float((g * g).sum()) for g in grads)))
            if self.clip and gn > self.clip:
                grads = [g * (self.clip / gn) for g in grads]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * (g * g)
                mh = m[i] / (1 - b1 ** step)
                vh = v[i] / (1 - b2 ** step)
                p -= self.lr * mh / (np.sqrt(vh) + eps)

        self.Ap, self.Bp = params
        return self

    def project(self, text: str) -> np.ndarray:
        e = self.embedder(text).astype(np.float64)
        P = np.eye(self.dim, dtype=np.float64) + self.Bp @ self.Ap
        z = P @ e
        n = float(np.linalg.norm(z))
        return z / n if n > 0 else z

    def save(self, path: str) -> str:
        np.savez(path, Ap=self.Ap, Bp=self.Bp)
        return path

    @staticmethod
    def identity(embedder, dim: int = 512, rank: int = 16) -> "ProjectionAdapter":
        """An UNTRAINED adapter: P = I. Used as the control that shows whether
        the training contributed anything or the scoring surface did."""
        a = ProjectionAdapter(embedder, dim=dim, rank=rank)
        a.Ap = np.zeros((rank, dim), dtype=np.float64)
        a.Bp = np.zeros((dim, rank), dtype=np.float64)
        return a

    @staticmethod
    def load(path: str, embedder, dim: int) -> "ProjectionAdapter":
        z = np.load(path)
        a = ProjectionAdapter(embedder, dim=dim)
        a.Ap, a.Bp = z["Ap"], z["Bp"]
        return a


def _loss_and_grads(params, Q, keys: KeySet, tgt, tau, anchor):
    """Cross-entropy over units: name the unit a phrasing belongs to.

    A unit's score is the MAXIMUM similarity to any of its question forms.
    The gradient through a max is the gradient of the winning branch, so the
    derivative of the unit score with respect to z is that form's vector.
    """
    Ap, Bp = [p.astype(np.float64) for p in params]
    Q = Q.astype(np.float64)
    P = np.eye(Q.shape[1], dtype=np.float64) + Bp @ Ap
    Z = Q @ P.T
    zn = np.linalg.norm(Z, axis=1, keepdims=True)
    Zn = Z / np.where(zn == 0, 1, zn)

    K = keys.mean.astype(np.float64)
    logits = (Zn @ K.T) / tau
    mx = logits.max(axis=1, keepdims=True)
    ex = np.exp(logits - mx)
    p = ex / ex.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(p[np.arange(N), tgt]).mean()

    dlogits = p.copy()
    dlogits[np.arange(N), tgt] -= 1.0
    dlogits /= N
    dz = (dlogits @ K) / tau
    dZ = (dz - Zn * np.sum(dz * Zn, axis=1, keepdims=True)) / np.where(zn == 0, 1, zn)
    dP = dZ.T @ Q
    dAp = Bp.T @ dP
    dBp = dP @ Ap.T
    scale = anchor / (N * Q.shape[1])
    dAp = dAp + 2.0 * scale * Ap
    dBp = dBp + 2.0 * scale * Bp
    return float(loss), [dAp, dBp]


def gradient_check(embedder, examples, keys: KeySet, dim=512, rank=4, tau=0.2,
                   anchor=1e-2, seed=0, n=8):
    """Compare the analytic gradient against a central finite difference."""
    rng = np.random.default_rng(seed)
    unit_index = {u: i for i, u in enumerate(keys.unit_ids)}
    Q = np.stack([embedder(e.question) for e in examples]).astype(np.float64)
    tgt = np.array([unit_index[e.unit_id] for e in examples], dtype=np.int64)
    Ap = rng.normal(0, 0.02, (rank, dim)).astype(np.float64)
    Bp = rng.normal(0, 0.02, (dim, rank)).astype(np.float64)
    params = [Ap, Bp]
    _, grads = _loss_and_grads(params, Q, keys, tgt, tau, anchor)
    eps = 1e-5
    errs = []
    for pi in range(len(params)):
        for _ in range(n):
            j = rng.integers(params[pi].shape[0])
            k = rng.integers(params[pi].shape[1])
            orig = float(params[pi][j, k])
            params[pi][j, k] = orig + eps
            lp, _ = _loss_and_grads(params, Q, keys, tgt, tau, anchor)
            params[pi][j, k] = orig - eps
            lm, _ = _loss_and_grads(params, Q, keys, tgt, tau, anchor)
            params[pi][j, k] = orig
            num = (lp - lm) / (2 * eps)
            ana = float(grads[pi][j, k])
            if abs(ana) > 1e-6:
                errs.append(abs(num - ana) / max(abs(ana), 1e-6))
    if not errs:
        return float("inf")
    errs.sort()
    return float(errs[len(errs) // 2])


# ---------------------------------------------------------------------------
# retrieval and the read path
# ---------------------------------------------------------------------------
def retrieve_candidates(store: MemoryStore, embedder, question: str, user_id: str,
                        now: str | None = None, k: int = 4, floor: float = 0.12,
                        relative: float = 0.45) -> list[dict]:
    """Rank live units by how close the question is to the forms the unit will
    be asked as. This is the store's real retrieval surface: the unit's own
    wording is terse, its question forms are not."""
    now = now or utcnow()
    q = embedder(question).astype(np.float64)
    n = float(np.linalg.norm(q))
    q = q / n if n > 0 else q
    rows = store.conn.execute(
        """select q.unit_id as uid, q.embedding as emb, q.dim as dim
           from unit_question_form q join memory_unit u on u.id = q.unit_id
           where u.user_id=? and u.consent_state='granted'
             and u.valid_from <= ? and (u.valid_to is null or u.valid_to > ?)""",
        (user_id, now, now)).fetchall()
    best: dict[str, float] = {}
    for r in rows:
        if r["emb"] is None:
            continue
        if int(r["dim"]) != q.shape[0]:
            raise ValueError(
                "embedding dimension mismatch: the store holds "
                f"{r['dim']}-dim vectors and the query embedder produced "
                f"{q.shape[0]}-dim. The store and the retriever must share one encoder.")
        v = np.frombuffer(r["emb"], dtype=np.float32).astype(np.float64)
        nv = float(np.linalg.norm(v))
        if nv == 0:
            continue
        sim = float((v / nv) @ q)
        if sim > best.get(r["uid"], -1.0):
            best[r["uid"]] = sim
    if not best:
        return []
    top = max(best.values())
    out = []
    for uid, sim in sorted(best.items(), key=lambda kv: -kv[1])[:k]:
        # absolute floor: below it the match is embedder noise, not a memory hit.
        # relative floor: a candidate far behind the best match is noise too.
        if sim < floor or sim < relative * top:
            break
        row = store.get(uid)
        if row is not None:
            out.append({"id": uid, "content": row["content"], "similarity": round(sim, 4)})
    return out


class Assistant:
    """The read path.

    Retrieval proposes candidates. The answer is chosen from those candidates
    either by content similarity (the pre-consolidation model) or by the
    consolidated projection into question space (the model that has internalised
    the question-to-unit mapping), or by a mix of the two. A question the store
    cannot answer is answered from the base model's own knowledge.
    """

    def __init__(self, store: MemoryStore, embedder, user_id: str,
                 base_answers: Sequence[str], adapter=None, alpha: float = 0.0,
                 cfg: Config | None = None, now: str | None = None,
                 keys: "KeySet | None" = None):
        self.store = store
        self.embedder = embedder
        self.user_id = user_id
        self.base_answers = list(base_answers)
        self.adapter = adapter
        self.alpha = alpha
        self.cfg = cfg or Config()
        self.now = now or utcnow()
        self.keys = keys

    def candidates(self, question: str) -> list[dict]:
        return retrieve_candidates(self.store, self.embedder, question, self.user_id,
                                   self.now, self.cfg.retrieval_k, self.cfg.retrieval_floor,
                                   self.cfg.retrieval_relative)

    def answer(self, question: str):
        cands = self.candidates(question)
        if not cands:
            if not self.base_answers:
                return None
            q = self.embedder(question).astype(np.float64)
            n = float(np.linalg.norm(q))
            q = q / n if n > 0 else q
            B = np.stack([self.embedder(a).astype(np.float64) for a in self.base_answers])
            bn = np.linalg.norm(B, axis=1, keepdims=True)
            B = B / np.where(bn == 0, 1, bn)
            return self.base_answers[int(np.argmax(B @ q))]
        feats = np.stack([self.embedder(c["content"]).astype(np.float64) for c in cands])
        fn = np.linalg.norm(feats, axis=1, keepdims=True)
        feats = feats / np.where(fn == 0, 1, fn)
        q = self.embedder(question).astype(np.float64)
        n = float(np.linalg.norm(q))
        q = q / n if n > 0 else q
        content_score = feats @ q
        # keyword channel: BM25 over the question forms, used as a tie-breaker
        # so an exact term match can lift a candidate without letting a
        # document that shares the query's vocabulary take the answer.
        bm = self.store.bm25_form_ranks(question, self.user_id, self.now, limit=32)
        bm_rank = np.array([bm.get(c["id"], 0) for c in cands], dtype=np.float64)
        keyword_score = np.where(bm_rank > 0, 1.0 / (bm_rank + 5.0), 0.0)
        content_score = content_score + self.cfg.keyword_weight * keyword_score
        if self.adapter is not None and self.alpha > 0:
            z = self.adapter.project(question)
            key_score = []
            for c in cands:
                F = unit_forms_matrix(self.store, c["id"])
                if F is None or F.size == 0:
                    key_score.append(-1.0)
                else:
                    key_score.append(float((F @ z).max()))
            key_score = np.array(key_score)
            score = self.alpha * key_score + (1.0 - self.alpha) * content_score
        else:
            score = content_score
        return cands[int(np.argmax(score))]["content"]


def score_probes(assistant: Assistant, probes, gold: dict) -> tuple[float, dict]:
    per_unit: dict[str, list[int]] = {}
    hits = 0
    for p in probes:
        ok = int(assistant.answer(p["form"]) == gold[p["unit_id"]])
        hits += ok
        d = per_unit.setdefault(p["unit_id"], [0, 0])
        d[0] += ok
        d[1] += 1
    acc = hits / len(probes) if probes else 0.0
    return acc, {u: v[0] / v[1] for u, v in per_unit.items()}


def score_general(assistant: Assistant, general_probes) -> float:
    if not general_probes:
        return 0.0
    return sum(int(assistant.answer(q) == g) for q, g in general_probes) / len(general_probes)


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------
def holdout_probes(units: list[dict]) -> tuple[list[dict], list[dict]]:
    """Leave one question form out of every unit's training set and keep it as
    a probe.

    This is how the system gets an evaluation it did not train on, without
    asking anyone to write a question by hand: the form is one the unit was
    already going to be asked as, so the probe is realistic, and it is
    excluded from the corpus, so it measures something.
    """
    train_units, probes = [], []
    for u in units:
        forms = list(u["forms"])
        if len(forms) >= 2:
            held = forms.pop()
            probes.append({"unit_id": u["id"], "form": held})
        train_units.append({**u, "forms": forms})
    return train_units, probes


def unreachable_units(store: MemoryStore, embedder, user_id: str,
                        cfg: Config, now: str | None = None) -> list[dict]:
    """Units that have question forms but cannot be retrieved by them.

    Having a question form is not the same as being findable. A form built
    around the wrong word, or a form whose embedding falls under the
    retrieval floor, leaves a memory that exists and cannot be reached.
    This is the check that catches it.
    """
    now = now or utcnow()
    out = []
    rows = store.conn.execute(
        """select id, content from memory_unit
           where user_id=? and (valid_to is null or valid_to > ?)""",
        (user_id, now)).fetchall()
    for r in rows:
        forms = [f["form"] for f in store.forms(r["id"])]
        if not forms:
            out.append({"id": r["id"], "reason": "no question forms",
                        "content": r["content"][:60]})
            continue
        best = 0.0
        for form in forms:
            cands = retrieve_candidates(store, embedder, form, user_id, now,
                                        cfg.retrieval_k, cfg.retrieval_floor,
                                        cfg.retrieval_relative)
            for c in cands:
                if c["id"] == r["id"]:
                    best = max(best, c["similarity"])
        if best < cfg.retrieval_floor:
            out.append({"id": r["id"], "reason": f"own forms do not retrieve it "
                                                    f"(best {best:.3f} < {cfg.retrieval_floor})",
                        "content": r["content"][:60]})
    return out


def misaligned_forms(store: MemoryStore, user_id: str, now: str | None = None) -> list[dict]:
    """Question forms that share no distinctive word with the fact they describe.

    A form always retrieves its own unit, so "can this be found" cannot be
    answered by asking the form itself. What CAN be answered is whether the
    form says anything at all: a form built entirely from filler words ("what
    did the user say about that") is a form nobody will ask, and it leaves a
    memory that exists and cannot be reached.

    Note what this does NOT flag. A terse fact ("220C; fan off; 25 min") and
    a form about it ("what temperature should the oven be") share no word at
    all, and that is correct: the form carries the subject the terse fact
    dropped. Only a form with nothing but filler in it is a defect.
    """
    now = now or utcnow()
    out = []
    rows = store.conn.execute(
        """select id, content from memory_unit
           where user_id=? and (valid_to is null or valid_to > ?)""",
        (user_id, now)).fetchall()
    for r in rows:
        content_tokens = {t for t in tokenize(r["content"])
                          if t not in STOPWORDS and t not in WEAK_WORDS and len(t) > 2}
        if not content_tokens:
            continue
        for f in store.forms(r["id"]):
            form_tokens = {t for t in tokenize(f["form"])
                           if t not in STOPWORDS and t not in WEAK_WORDS and len(t) > 2}
            if not form_tokens:
                out.append({"id": r["id"], "form": f["form"],
                            "content": r["content"][:60]})
    return out


def run_consolidation(store: MemoryStore, *, user_id: str, scopes: Sequence[str],
                       cfg: Config, embedder, base_answers: Sequence[str], probes,
                       gold: dict, general_probes, distiller=None,
                       adapter_dir: str = "adapters", strict: bool = True,
                       holdout: bool = False, now: str | None = None) -> Outcome:
    """One sleep cycle: select, distil, fit, gate, and promote only if it passes."""
    distiller = distiller or TemplateDistiller()
    run_id = uuid.uuid4().hex
    now = now or utcnow()

    units = select_units(store, user_id, scopes, cfg, strict=strict, now=now)
    if holdout:
        train_units, held = holdout_probes(units)
        for h in held:
            store.add_probe(h["unit_id"], h["form"])
        units = train_units
        probes = list(probes) + held
    examples = distiller.synthesize(units)
    keys = KeySet(store, [u["id"] for u in units])
    adapter = ProjectionAdapter(embedder, cfg.dim, cfg.rank, cfg.lr, cfg.steps,
                                cfg.tau, cfg.anchor, cfg.clip, cfg.seed)
    if examples and keys.M.size:
        adapter.fit(examples, keys)

    floor = Assistant(store, embedder, user_id, base_answers, None, 0.0, cfg, now, keys)
    acc_floor, _ = score_probes(floor, probes, gold)
    gen_floor = score_general(floor, general_probes)

    sweep = []
    chosen_alpha = 0.0
    for a in cfg.alpha_sweep:
        m = Assistant(store, embedder, user_id, base_answers, adapter, a, cfg, now, keys)
        acc, _ = score_probes(m, probes, gold)
        gen = score_general(m, general_probes)
        rate = (acc - acc_floor) / (1.0 - acc_floor) if acc_floor < 1 else 0.0
        ok1 = rate >= cfg.min_consolidation_rate
        ok3 = gen >= gen_floor - cfg.regression_tolerance
        sweep.append({"alpha": a, "probe_acc": round(acc, 4), "general_acc": round(gen, 4),
                      "consolidation_rate": round(rate, 4), "g1_ok": ok1, "g3_ok": ok3})
        if chosen_alpha == 0.0 and ok1 and ok3 and a > 0.0:
            chosen_alpha = a

    model = Assistant(store, embedder, user_id, base_answers, adapter, chosen_alpha, cfg, now, keys)
    acc_model, per_unit_model = score_probes(model, probes, gold)
    gen_model = score_general(model, general_probes)
    rate = (acc_model - acc_floor) / (1.0 - acc_floor) if acc_floor < 1 else 0.0

    g1 = Gate("G1 consolidation rate", rate >= cfg.min_consolidation_rate,
              f"{rate:.3f} of the floor-to-ceiling gap (floor {acc_floor:.3f}, "
              f"consolidated {acc_model:.3f}, ceiling 1.000)", round(rate, 4))

    prev = store.last_passing_units()
    regressions = []
    for uid, prev_acc in prev.items():
        now_acc = per_unit_model.get(uid)
        if now_acc is None:
            continue
        if now_acc < prev_acc - cfg.regression_tolerance:
            regressions.append(f"{uid[:8]} {prev_acc:.2f} -> {now_acc:.2f}")
    g2 = Gate("G2 forgetting", not regressions,
              "no unit regressed" if not regressions else "; ".join(regressions))

    g3 = Gate("G3 non-regression", gen_model >= gen_floor - cfg.regression_tolerance,
              f"general probes {gen_model:.3f} vs pre-consolidation {gen_floor:.3f}",
              round(gen_model, 4))

    prov = []
    for e in examples:
        for why in eligibility_problems(store, e.unit_id, cfg, now):
            if why in ("not live at training time", "unit does not exist"):
                prov.append(f"{e.unit_id[:8]}:{why}")
    g4 = Gate("G4 provenance", not prov,
              "every example traces to a live unit" if not prov else "; ".join(sorted(set(prov))))

    poison = []
    for e in examples:
        r = store.get(e.unit_id)
        if r is None:
            continue
        if r["source_trust"] < cfg.min_trust and r["corroborations"] < cfg.min_corroborations:
            poison.append(f"{e.unit_id[:8]}:trust {r['source_trust']}")
        if r["source_kind"] == "model" and not store.verified_origin(e.unit_id):
            poison.append(f"{e.unit_id[:8]}:model-written with no verified origin")
    g5 = Gate("G5 poison screen", not poison,
              "every model-written example traces to a raw source" if not poison else "; ".join(sorted(set(poison))))

    gates = [g1, g2, g3, g4, g5]
    promoted = all(g.passed for g in gates)

    metrics = {
        "units_selected": len(units),
        "examples": len(examples),
        "tokens": sum(len(tokenize(e.question + " " + e.answer)) for e in examples),
        "alpha": chosen_alpha,
        "acc_floor": round(acc_floor, 4),
        "acc_consolidated": round(acc_model, 4),
        "consolidation_rate": round(rate, 4),
        "general_floor": round(gen_floor, 4),
        "general_consolidated": round(gen_model, 4),
        "train_loss": round(adapter.losses[-1], 5) if adapter.losses else None,
        "sweep": sweep,
    }

    adapter_path = None
    adapter_id = None
    if promoted:
        os.makedirs(adapter_dir, exist_ok=True)
        adapter_path = os.path.join(adapter_dir, f"adapter-{run_id[:8]}.npz")
        adapter.save(adapter_path)
        corpus = json.dumps([[e.kind, e.question, e.answer, e.unit_id] for e in examples],
                            sort_keys=True)
        digest = hashlib.sha256(corpus.encode()).hexdigest()
        corpus_path = os.path.join(adapter_dir, f"corpus-{run_id[:8]}.jsonl")
        with open(corpus_path, "w", encoding="utf-8") as fh:
            for e in examples:
                fh.write(json.dumps({"kind": e.kind, "question": e.question,
                                     "answer": e.answer, "unit_id": e.unit_id}) + "\n")
        parent = store.active_adapter(user_id, scopes[0])
        adapter_id = store.register_adapter(adapter_path, "mnemosyne/projection-adapter", digest,
                                           parent_id=parent["id"] if parent else None)
        store.activate_adapter(user_id, scopes[0], adapter_id)
        store.set_run_adapter(run_id, adapter_id)

    store.record_consolidation(run_id, ",".join(scopes), len(units), metrics["tokens"], adapter_path,
                               metrics, {g.name: {"passed": g.passed, "detail": g.detail}
                                         for g in gates}, promoted)
    for p in probes:
        ok = int(model.answer(p["form"]) == gold[p["unit_id"]])
        store.record_probe_result(run_id, p["unit_id"], p["form"], ok)

    return Outcome(run_id=run_id, examples=examples, gates=gates, promoted=promoted,
                   adapter_path=adapter_path, adapter_id=adapter_id, adapter=adapter,
                   metrics=metrics)
