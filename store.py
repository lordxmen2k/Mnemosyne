#!/usr/bin/env python3
"""
Self-contained memory store for a self-updating assistant.

One SQLite file. No server, no extension, no daemon. FTS5 for keyword search,
numpy for exact vector search over stored embeddings.

  from store import MemoryStore, HashingEmbedder
  st = MemoryStore("memory.db")
  st.add_unit(kind="fact", content="220C; fan off; 25 min",
              question_forms=["what temperature should the oven be"], ...)
  st.search("what temperature do I preheat the oven to")

Swap the embedder for a real model by passing embed_fn=... to MemoryStore.
The default HashingEmbedder is lexical (token hashing), offline and
deterministic: it proves the retrieval plumbing, not semantics.

Apache-2.0.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Iterable, Sequence

import numpy as np

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

create table if not exists memory_unit (
  id               text primary key,
  user_id          text not null,
  scope            text not null default 'user',
  kind             text not null,
  content          text not null,
  keywords         text not null default '',
  tags             text not null default '',
  contextual_desc  text,
  source_kind      text not null,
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
create index if not exists idx_unit_user_scope on memory_unit(user_id, scope, valid_to);
create index if not exists idx_unit_valid_to  on memory_unit(valid_to);
create index if not exists idx_unit_created    on memory_unit(created_at);

-- The retrieval surface: the QUESTION a fact will be asked as, with its own
-- embedding. A query is matched here, not against the fact's own wording.
create table if not exists unit_question_form (
  unit_id   text not null references memory_unit(id) on delete cascade,
  form      text not null,
  kind      text not null default 'paraphrase',
  embedding blob,
  dim       integer not null default 0,
  hit_count integer not null default 0,
  primary key (unit_id, form)
);
create index if not exists idx_qf_unit on unit_question_form(unit_id);

create table if not exists unit_link (
  src        text not null references memory_unit(id) on delete cascade,
  dst        text not null references memory_unit(id) on delete cascade,
  relation   text not null default 'related',
  created_at text not null default (datetime('now')),
  primary key (src, dst, relation)
);

create table if not exists unit_provenance (
  unit_id  text not null references memory_unit(id) on delete cascade,
  src_unit text not null default '',
  role     text not null,
  ref      text not null default '',
  primary key (unit_id, src_unit, role, ref)
);

create table if not exists consolidation_run (
  id           text primary key,
  adapter_id   text,
  scope        text not null,
  units_in     integer not null,
  tokens_in    integer not null,
  adapter_path text,
  metrics      text,
  gate_result  text,
  promoted     integer not null default 0,
  created_at   text not null default (datetime('now'))
);

create table if not exists adapter (
  id           text primary key,
  path         text not null,
  base_model   text not null,
  parent_id    text references adapter(id),
  dataset_hash text not null,
  created_at   text not null default (datetime('now'))
);

create virtual table if not exists unit_fts using fts5(
  unit_id UNINDEXED, content, keywords, tags, contextual_desc,
  tokenize='porter unicode61');

create virtual table if not exists question_fts using fts5(
  unit_id UNINDEXED, form,
  tokenize='porter unicode61');
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class HashingEmbedder:
    """Deterministic offline embedder: signed hashing trick over unigrams and
    bigrams. Lexical, not semantic. Swap for a real encoder when you have one."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def __call__(self, text: str) -> np.ndarray:
        toks = tokenize(text)
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in toks:
            h = hashlib.blake2b(tok.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            v[idx] += 1.0 if (h[4] & 1) else -1.0
        for a, b in zip(toks, toks[1:]):
            bg = (a + "_" + b).encode()
            h = hashlib.blake2b(bg, digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            v[idx] += 0.5 if (h[4] & 1) else -0.5
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v


@dataclass
class Hit:
    unit_id: str
    kind: str
    content: str
    scope: str
    valid_from: str
    valid_to: str | None
    source_kind: str
    source_ref: str | None
    score: float
    fts_rank: int | None = None
    vec_rank: int | None = None
    matched_form: str | None = None

    def as_row(self) -> tuple:
        return (self.unit_id, self.kind, self.content[:70], self.scope,
                f"{self.score:.4f}", self.fts_rank, self.vec_rank)


class MemoryStore:
    def __init__(self, path: str = "memory.db", embed_fn: Callable[[str], np.ndarray] | None = None):
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self.embed = embed_fn or HashingEmbedder()

    # ---------- writes ----------
    def add_unit(self, *, user_id: str, content: str, kind: str = "fact",
                 scope: str = "user", question_forms: Sequence[str] = (),
                 source_kind: str = "conversation", source_ref: str | None = None,
                 source_trust: int = 50, valid_from: str | None = None,
                 confidence: float = 0.5, sensitivity: str = "internal",
                 consent_state: str = "granted", keywords: Sequence[str] = (),
                 tags: Sequence[str] = (), contextual_desc: str | None = None,
                 corroborations: int = 0, provenance: Iterable[tuple[str, str, str]] = (),
                 unit_id: str | None = None) -> str:
        uid = unit_id or uuid.uuid4().hex
        now = utcnow()
        vf = valid_from or now
        emb = self.embed(content)
        self.conn.execute(
            """insert into memory_unit
               (id,user_id,scope,kind,content,keywords,tags,contextual_desc,source_kind,
                source_ref,source_trust,valid_from,created_at,confidence,sensitivity,
                consent_state,corroborations,embedding,dim)
               values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (uid, user_id, scope, kind, content, " ".join(keywords), " ".join(tags),
             contextual_desc, source_kind, source_ref, source_trust, vf, now,
             confidence, sensitivity, consent_state, corroborations,
             emb.astype(np.float32).tobytes(), int(emb.shape[0])))
        self.conn.execute(
            "insert into unit_fts(unit_id,content,keywords,tags,contextual_desc) values (?,?,?,?,?)",
            (uid, content, " ".join(keywords), " ".join(tags), contextual_desc or ""))
        for form in question_forms:
            self._add_form(uid, form)
        for src_unit, role, ref in provenance:
            self.conn.execute(
                "insert or ignore into unit_provenance(unit_id,src_unit,role,ref) values (?,?,?,?)",
                (uid, src_unit, role, ref))
        self.conn.commit()
        return uid

    def _fts_delete(self, table: str, unit_id: str, form: str | None = None) -> None:
        """FTS5 accepts only a rowid predicate on DELETE, so look the rowids up
        first and delete them by rowid."""
        if form is None:
            rows = self.conn.execute(
                f"select rowid from {table} where unit_id=?", (unit_id,)).fetchall()
        else:
            rows = self.conn.execute(
                f"select rowid from {table} where unit_id=? and form=?",
                (unit_id, form)).fetchall()
        for r in rows:
            self.conn.execute(f"delete from {table} where rowid=?", (r[0],))

    def _add_form(self, unit_id: str, form: str, kind: str = "paraphrase") -> None:
        emb = self.embed(form)
        self.conn.execute(
            """insert or replace into unit_question_form(unit_id,form,kind,embedding,dim)
               values (?,?,?,?,?)""",
            (unit_id, form, kind, emb.astype(np.float32).tobytes(), int(emb.shape[0])))
        self._fts_delete("question_fts", unit_id, form)
        self.conn.execute(
            "insert into question_fts(unit_id,form) values (?,?)", (unit_id, form))

    def link(self, src: str, dst: str, relation: str = "related") -> None:
        self.conn.execute(
            "insert or ignore into unit_link(src,dst,relation) values (?,?,?)",
            (src, dst, relation))
        self.conn.commit()

    def supersede(self, old_id: str, new_id: str, compound_content: str | None = None) -> None:
        """Close the validity window of old_id at new_id's valid_from, mark it
        expired, link it forward, and keep the row (nothing is deleted)."""
        row = self.conn.execute(
            "select valid_from, content from memory_unit where id=?", (new_id,)).fetchone()
        if row is None:
            raise KeyError(f"new unit {new_id} not found")
        now = utcnow()
        new_valid_from = row["valid_from"]
        old = self.conn.execute(
            "select content from memory_unit where id=?", (old_id,)).fetchone()
        new_content = compound_content or old["content"]
        self.conn.execute(
            """update memory_unit
               set valid_to=?, expired_at=?, superseded_by=?, content=?
               where id=?""",
            (new_valid_from, now, new_id, new_content, old_id))
        self._fts_delete("unit_fts", old_id)
        self.conn.execute(
            "insert into unit_fts(unit_id,content,keywords,tags,contextual_desc) "
            "select id,content,keywords,tags,coalesce(contextual_desc,'') "
            "from memory_unit where id=?", (old_id,))
        self.conn.execute(
            "insert or ignore into unit_provenance(unit_id,src_unit,role,ref) values (?,?,?,?)",
            (new_id, old_id, "supersedes", ""))
        self.conn.commit()

    # ---------- reads ----------
    def _fts_match(self, q: str) -> str:
        toks = tokenize(q)
        if not toks:
            return ""
        return " OR ".join('"' + t.replace('"', '""') + '"' for t in toks)

    def _fts_hits(self, q: str, user_id: str, now: str, limit: int) -> dict[str, int]:
        match = self._fts_match(q)
        if not match:
            return {}
        out: dict[str, int] = {}
        for table in ("question_fts", "unit_fts"):
            try:
                rows = self.conn.execute(
                    f"""select {table}.unit_id as uid, bm25({table}) as score
                        from {table} join memory_unit u on u.id = {table}.unit_id
                        where {table} match ?
                          and u.user_id=? and u.consent_state='granted'
                          and u.valid_from <= ?
                          and (u.valid_to is null or u.valid_to > ?)
                        order by score limit ?""",
                    (match, user_id, now, now, limit)).fetchall()
            except sqlite3.OperationalError:
                rows = []
            for i, r in enumerate(rows):
                if r["uid"] not in out:
                    out[r["uid"]] = i + 1
        return out

    def _vec_hits(self, q: str, user_id: str, now: str, limit: int,
                  target: str, min_sim: float = 0.10) -> tuple[dict[str, int], dict[str, str]]:
        qv = self.embed(q)
        if target == "content":
            rows = self.conn.execute(
                """select id as uid, embedding, dim from memory_unit
                   where user_id=? and consent_state='granted'
                     and valid_from <= ?
                     and (valid_to is null or valid_to > ?) and embedding is not null""",
                (user_id, now, now)).fetchall()
            forms: dict[str, str] = {}
        else:
            rows = self.conn.execute(
                """select q.unit_id as uid, q.embedding as embedding, q.dim as dim
                   from unit_question_form q join memory_unit u on u.id=q.unit_id
                   where u.user_id=? and u.consent_state='granted'
                     and u.valid_from <= ?
                     and (u.valid_to is null or u.valid_to > ?) and q.embedding is not null""",
                (user_id, now, now)).fetchall()
            forms = {r["uid"]: r["form"] for r in self.conn.execute(
                """select q.unit_id as uid, q.form as form from unit_question_form q
                   join memory_unit u on u.id=q.unit_id
                   where u.user_id=? and u.consent_state='granted'
                     and u.valid_from <= ?
                     and (u.valid_to is null or u.valid_to > ?)""",
                (user_id, now, now)).fetchall()}
        if not rows:
            return {}, forms
        mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        sims = mat @ qv
        # A similarity floor: without it every unit in scope gets a rank, and
        # units that share no vocabulary with the query still enter the results.
        keep = np.where(sims >= min_sim)[0]
        if keep.size == 0:
            return {}, forms
        order = keep[np.argsort(-sims[keep])][:limit]
        return ({rows[int(i)]["uid"]: rank + 1 for rank, i in enumerate(order)}, forms)

    def search(self, query: str, user_id: str, k: int = 8, *, now: str | None = None,
               target: str = "question", scope: str | None = None,
               personal_prior: float = 1.15) -> list[Hit]:
        """target='question' retrieves against the prospective question forms
        (the designed path). target='content' retrieves against the fact text
        (the naive path, kept for comparison).

        personal_prior is a multiplicative tie-breaker in favour of a personal
        fact over an acquired document, because a user's own statement outranks
        a web page that happens to share vocabulary with the query. It is
        multiplicative on purpose: an additive bonus larger than a single RRF
        contribution swamps the ranking signal instead of breaking a tie."""
        now = now or utcnow()
        fts = self._fts_hits(query, user_id, now, k * 4)
        vec, forms = self._vec_hits(query, user_id, now, k * 4, target)
        fused: dict[str, float] = {}
        for ranks in (fts, vec):
            for uid, rank in ranks.items():
                fused[uid] = fused.get(uid, 0.0) + 1.0 / (60 + rank)
        if fused:
            scopes = dict(self.conn.execute(
                "select id, scope from memory_unit where id in (%s)" %
                ",".join("?" * len(fused)), list(fused)).fetchall())
            for uid in fused:
                if scopes.get(uid) == "user":
                    fused[uid] *= personal_prior
        if scope:
            allowed = {r["id"] for r in self.conn.execute(
                "select id from memory_unit where user_id=? and scope=?", (user_id, scope))}
            fused = {u: s for u, s in fused.items() if u in allowed}
        hits: list[Hit] = []
        for uid, score in sorted(fused.items(), key=lambda kv: -kv[1])[:k]:
            r = self.conn.execute("select * from memory_unit where id=?", (uid,)).fetchone()
            hits.append(Hit(
                unit_id=uid, kind=r["kind"], content=r["content"], scope=r["scope"],
                valid_from=r["valid_from"], valid_to=r["valid_to"],
                source_kind=r["source_kind"], source_ref=r["source_ref"],
                score=score, fts_rank=fts.get(uid), vec_rank=vec.get(uid),
                matched_form=forms.get(uid)))
        for h in hits:
            self.conn.execute(
                "update memory_unit set access_count=access_count+1, last_accessed=? where id=?",
                (now, h.unit_id))
        self.conn.commit()
        return hits

    def hit_form(self, unit_id: str, form: str) -> None:
        self.conn.execute(
            "update unit_question_form set hit_count=hit_count+1 where unit_id=? and form=?",
            (unit_id, form))

    def get(self, unit_id: str) -> sqlite3.Row | None:
        return self.conn.execute("select * from memory_unit where id=?", (unit_id,)).fetchone()

    def forms(self, unit_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "select * from unit_question_form where unit_id=? order by hit_count desc", (unit_id,)).fetchall()

    def stats(self, user_id: str) -> dict:
        q = lambda sql, args=(): self.conn.execute(sql, args).fetchone()[0]
        return {
            "units": q("select count(*) from memory_unit where user_id=?", (user_id,)),
            "units_live": q("""select count(*) from memory_unit where user_id=?
                               and (valid_to is null or valid_to > ?)""", (user_id, utcnow())),
            "question_forms": q("""select count(*) from unit_question_form q
                                   join memory_unit u on u.id=q.unit_id where u.user_id=?""",
                                (user_id,)),
            "superseded": q("""select count(*) from memory_unit where user_id=? and superseded_by is not null""",
                             (user_id,)),
            "links": q("""select count(*) from unit_link l join memory_unit u on u.id=l.src
                           where u.user_id=?""", (user_id,)),
            "bytes": self.conn.execute("pragma page_count").fetchone()[0] * 4096,
        }

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()
