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

import asyncio
import hashlib
import json
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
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

-- Held-out evaluation set. Kept OUT of unit_question_form on purpose: a form
-- that appears in training can never measure whether a consolidation worked.
create table if not exists probe_suite (
  id         text primary key,
  unit_id    text not null references memory_unit(id) on delete cascade,
  form       text not null,
  kind       text not null default 'held_out',
  created_at text not null default (datetime('now'))
);

create table if not exists probe_result (
  id         text primary key,
  run_id     text not null,
  unit_id    text not null,
  form       text not null,
  correct    integer not null,
  created_at text not null default (datetime('now'))
);

-- Hard deletion leaves a tombstone: what was deleted, when, why, and a hash of
-- the content. The content itself is NOT kept, so the audit trail cannot leak
-- the thing the user asked to forget.
create table if not exists tombstone (
  id           text primary key,
  unit_id      text not null,
  user_id      text not null,
  reason       text,
  content_hash text,
  deleted_at   text not null default (datetime('now'))
);

create table if not exists adapter_activation (
  id          text primary key,
  user_id     text not null,
  scope       text not null,
  adapter_id  text not null references adapter(id),
  active      integer not null default 1,
  created_at  text not null default (datetime('now'))
);

create virtual table if not exists question_fts using fts5(
  unit_id UNINDEXED, form,
  tokenize='porter unicode61');
"""


# Words that are grammatical rather than topical. They are dropped when a
# question form is built around a fact, and they are ignored when deciding
# whether a form is about the same thing as its fact.
WEAK_WORDS = frozenset("""
remember said say tell told think want need please always never really much
many going something anything about because until while again further once
that this there then than when where like some such only own same too
user assistant mention talk know thing things stuff whatever really actually
""".split())


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


TOKEN_RE = re.compile(r"[a-z0-9]+")

# Common words carry no retrieval signal but dominate a hashed embedding: with
# them left in, every question matches every stored question on "what" and
# "the". They are dropped at embedding time only; the stored text is intact.
# Changing this list changes every embedding, so an existing store has to be
# re-embedded.
STOPWORDS = frozenset("""
i me my myself we our ours ourselves you your yours yourself yourselves
he him his himself she her hers herself it its itself they them their theirs
themselves what which who whom this that these those am is are was were be been
being have has had having do does did doing a an the and but if or because as
until while of at by for with about against between into through during before
after above below to from up down in out on off over under again further then
once here there when where why how all any both each few more most other some
such no nor not only own same so than too very can will just don should now
""".split())


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class HashingEmbedder:
    """Deterministic offline embedder: signed hashing trick over unigrams and
    bigrams. Lexical, not semantic. Swap for a real encoder when you have one."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def __call__(self, text: str) -> np.ndarray:
        toks = [t for t in tokenize(text) if t not in STOPWORDS]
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


class AsyncEmbedder:
    """Wraps an async embed function as a synchronous callable.

    An application that already has an async embedding client can hand it
    over directly:

        store = MemoryStore("memory.db", embed_fn=AsyncEmbedder(llm.embed))

    The coroutine runs on a private event loop in a worker thread, so the
    store and the pipeline stay synchronous and no event loop is blocked.
    """

    def __init__(self, coro_fn):
        self.coro_fn = coro_fn
        self._loop = None
        self._thread = None

    def _ensure(self):
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
            self._thread.start()

    def __call__(self, text: str) -> np.ndarray:
        self._ensure()
        fut = asyncio.run_coroutine_threadsafe(self.coro_fn(text), self._loop)
        return np.asarray(fut.result())


class MemoryStore:
    def __init__(self, path: str = "memory.db", embed_fn: Callable[[str], np.ndarray] | None = None):
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self.embed = embed_fn or HashingEmbedder()
        # the encoder dimension is a property of the encoder, not a setting
        self.embed_dim = int(np.asarray(self.embed("dimension probe")).shape[0])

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
            "select content, valid_from, superseded_by from memory_unit where id=?",
            (old_id,)).fetchone()
        if old is None:
            raise KeyError(f"unit {old_id} not found")
        if old["valid_from"] and new_valid_from < old["valid_from"]:
            raise ValueError(
                f"replacement becomes valid at {new_valid_from}, before the unit it "
                f"supersedes became valid at {old['valid_from']}; that would open a "
                f"backwards validity window")
        if old["superseded_by"] is not None:
            raise ValueError(
                f"unit {old_id} is already superseded by {old['superseded_by']}")
        new_content = compound_content or old["content"]
        self.conn.execute(
            """update memory_unit
               set valid_to=?, expired_at=?, superseded_by=?, content=?
               where id=?""",
            (new_valid_from, now, new_id, new_content, old_id))
        self.conn.execute(
            "insert or ignore into unit_provenance(unit_id,src_unit,role,ref) values (?,?,?,?)",
            (new_id, old_id, "supersedes", ""))
        self.conn.commit()

    # ---------- reads ----------
    def _fts_match(self, q: str) -> str:
        toks = [t for t in tokenize(q) if t not in STOPWORDS]
        if not toks:
            return ""
        return " OR ".join('"' + t.replace('"', '""') + '"' for t in toks)

    def bm25_form_ranks(self, query: str, user_id: str, now: str | None = None,
                        limit: int = 32) -> dict[str, int]:
        """Keyword ranks over the question forms, best first.

        This is the store's keyword channel. It searches the FORMS, not the
        content: a terse fact's own wording is not the text a user queries
        with, and matching content would hand the answer to whichever
        document happens to share the query's vocabulary.
        """
        now = now or utcnow()
        match = self._fts_match(query)
        if not match:
            return {}
        try:
            rows = self.conn.execute(
                """select question_fts.unit_id as uid, bm25(question_fts) as score
                   from question_fts join memory_unit u on u.id = question_fts.unit_id
                   where question_fts match ?
                     and u.user_id=? and u.consent_state='granted'
                     and u.valid_from <= ?
                     and (u.valid_to is null or u.valid_to > ?)
                   order by score limit ?""",
                (match, user_id, now, now, limit)).fetchall()
        except sqlite3.OperationalError:
            return {}
        return {r["uid"]: i + 1 for i, r in enumerate(rows)}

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
            "tombstoned": q("select count(*) from tombstone where user_id=?", (user_id,)),
            "units_without_forms": q(
                """select count(*) from memory_unit u where u.user_id=?
                   and not exists (select 1 from unit_question_form f where f.unit_id=u.id)""",
                (user_id,)),
            "links": q("""select count(*) from unit_link l join memory_unit u on u.id=l.src
                           where u.user_id=?""", (user_id,)),
            "bytes": self.conn.execute("pragma page_count").fetchone()[0] * 4096,
        }

    # ---------- probes, adapters, activations ----------
    def add_probe(self, unit_id: str, form: str, kind: str = "held_out") -> None:
        self.conn.execute(
            "insert into probe_suite(id,unit_id,form,kind,created_at) values (?,?,?,?,?)",
            (uuid.uuid4().hex, unit_id, form, kind, utcnow()))
        self.conn.commit()

    def probes(self, unit_id: str | None = None) -> list[sqlite3.Row]:
        if unit_id is None:
            return self.conn.execute(
                "select * from probe_suite order by unit_id, form").fetchall()
        return self.conn.execute(
            "select * from probe_suite where unit_id=? order by form", (unit_id,)).fetchall()

    def record_probe_result(self, run_id: str, unit_id: str, form: str, correct: int) -> None:
        self.conn.execute(
            "insert into probe_result(id,run_id,unit_id,form,correct,created_at) values (?,?,?,?,?,?)",
            (uuid.uuid4().hex, run_id, unit_id, form, correct, utcnow()))
        self.conn.commit()

    def last_passing_units(self) -> dict[str, float]:
        """unit_id -> probe accuracy achieved by a PROMOTED run."""
        rows = self.conn.execute(
            """select r.unit_id as uid, avg(r.correct) as acc
               from probe_result r join consolidation_run c on c.id = r.run_id
               where c.promoted = 1 group by r.unit_id""").fetchall()
        return {r["uid"]: r["acc"] for r in rows}

    def register_adapter(self, path: str, base_model: str, dataset_hash: str,
                         parent_id: str | None = None) -> str:
        aid = uuid.uuid4().hex
        self.conn.execute(
            "insert into adapter(id,path,base_model,parent_id,dataset_hash,created_at) values (?,?,?,?,?,?)",
            (aid, path, base_model, parent_id, dataset_hash, utcnow()))
        self.conn.commit()
        return aid

    def verified_origin(self, unit_id: str) -> bool:
        """True if a unit can be traced to something that is not itself
        model-generated.

        A unit written by the reflection pass is an EXTRACTION from a raw
        turn, not an invention, so it inherits the trust of that turn. A unit
        with no such chain is the model talking, and the poison screen must
        refuse it.
        """
        rows = self.conn.execute(
            """select p.src_unit, p.role, u.source_kind
               from unit_provenance p
               left join memory_unit u on u.id = p.src_unit
               where p.unit_id = ?""", (unit_id,)).fetchall()
        for r in rows:
            if r["role"] not in ("extracted_from", "human", "corroborates"):
                continue
            if not r["src_unit"]:
                return True          # extracted from a raw source
            if r["source_kind"] != "model":
                return True          # traced to a non-model unit
        return False

    def find_units(self, user_id: str, text: str) -> list:
        """Units whose content or question forms contain this text."""
        pat = f"%{text}%"
        rows = self.conn.execute(
            """select distinct u.id as id, u.content as content from memory_unit u
               left join unit_question_form f on f.unit_id = u.id
               where u.user_id=? and (u.content like ? or f.form like ?)
               order by u.created_at""", (user_id, pat, pat)).fetchall()
        return [{"id": r["id"], "content": r["content"]} for r in rows]

    def forget(self, unit_id: str, reason: str = "user request") -> bool:
        """Hard delete a unit, keeping only a tombstone for the audit trail.

        Supersession is not erasure. An invalidated fact stays in the store
        forever, and a fact that was trained into an adapter is still inside
        that adapter. This removes the row, its question forms, its links, its
        provenance and its probes, and records what happened and when.

        The tombstone holds a hash of the content, not the content, so the
        audit trail cannot leak what was asked to be forgotten. An adapter
        trained on the forgotten unit still knows it: retrain or roll back the
        adapter to complete the erasure.
        """
        row = self.conn.execute(
            "select id, user_id, content from memory_unit where id=?", (unit_id,)).fetchone()
        if row is None:
            return False
        self.conn.execute(
            "insert into tombstone(id,unit_id,user_id,reason,content_hash,deleted_at) "
            "values (?,?,?,?,?,?)",
            (uuid.uuid4().hex, unit_id, row["user_id"], reason,
             hashlib.sha256(row["content"].encode()).hexdigest()[:16], utcnow()))
        self.conn.execute("delete from unit_question_form where unit_id=?", (unit_id,))
        self.conn.execute("delete from unit_provenance where unit_id=? or src_unit=?",
                          (unit_id, unit_id))
        self.conn.execute("delete from unit_link where src=? or dst=?", (unit_id, unit_id))
        self.conn.execute("delete from probe_suite where unit_id=?", (unit_id,))
        self.conn.execute("delete from probe_result where unit_id=?", (unit_id,))
        self._fts_delete("question_fts", unit_id)
        self.conn.execute("delete from memory_unit where id=?", (unit_id,))
        self.conn.commit()
        return True

    def tombstones(self, user_id: str | None = None) -> list:
        """The erasure audit trail. Content hashes, never content."""
        if user_id is None:
            return self.conn.execute(
                "select * from tombstone order by deleted_at").fetchall()
        return self.conn.execute(
            "select * from tombstone where user_id=? order by deleted_at",
            (user_id,)).fetchall()

    def get_adapter_hash(self, adapter_id: str) -> str | None:
        row = self.conn.execute(
            "select dataset_hash from adapter where id=?", (adapter_id,)).fetchone()
        return row["dataset_hash"] if row else None

    def set_run_adapter(self, run_id: str, adapter_id: str) -> None:
        self.conn.execute("update consolidation_run set adapter_id=? where id=?", (adapter_id, run_id))
        self.conn.commit()

    def activate_adapter(self, user_id: str, scope: str, adapter_id: str) -> None:
        self.conn.execute(
            "update adapter_activation set active=0 where user_id=? and scope=?", (user_id, scope))
        self.conn.execute(
            "insert into adapter_activation(id,user_id,scope,adapter_id,active,created_at) values (?,?,?,?,1,?)",
            (uuid.uuid4().hex, user_id, scope, adapter_id, utcnow()))
        self.conn.commit()

    def active_adapter(self, user_id: str, scope: str = "user") -> sqlite3.Row | None:
        return self.conn.execute(
            "select a.*, act.created_at as activated_at from adapter_activation act "
            "join adapter a on a.id = act.adapter_id "
            "where act.user_id=? and act.scope=? and act.active=1 "
            "order by act.created_at desc limit 1", (user_id, scope)).fetchone()

    def record_consolidation(self, run_id: str, scope: str, units_in: int, tokens_in: int,
                             adapter_path: str | None, metrics: dict, gate_result: dict,
                             promoted: bool) -> None:
        self.conn.execute(
            """insert or replace into consolidation_run
               (id,adapter_id,scope,units_in,tokens_in,adapter_path,metrics,gate_result,promoted,created_at)
               values (?,?,?,?,?,?,?,?,?,?)""",
            (run_id, None, scope, units_in, tokens_in, adapter_path,
             json.dumps(metrics), json.dumps(gate_result), 1 if promoted else 0, utcnow()))
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()
