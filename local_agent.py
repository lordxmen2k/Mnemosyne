#!/usr/bin/env python3
"""
A local conversational agent over the Mnemosyne store.

Short-term context (this session's turns) plus long-term memory (the store),
answered by a local model served over an OpenAI-compatible endpoint.

    # with a local model server (llama.cpp, vLLM, Ollama, LM Studio)
    python3 local_agent.py chat --base-url http://127.0.0.1:8080/v1 --model Qwen3.5-4B

    # offline, no server: a deterministic stand-in that exercises the same wiring
    python3 local_agent.py chat --stub

    python3 local_agent.py reflect        # the nightly pass
    python3 local_agent.py consolidate     # consolidation, gates, promotion
    python3 local_agent.py status

Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from pipeline import (Assistant, Config, KeySet, run_consolidation,
                      misaligned_forms, select_units, unreachable_units)
from store import HashingEmbedder, MemoryStore, STOPWORDS, WEAK_WORDS, tokenize, utcnow

DEFAULT_DB = "memory.db"
DEFAULT_USER = "local"
SCOPES = ["user", "topic:cooking"]

SYSTEM_RECALL = """You are the assistant for a personal memory system.
Answer the user from the MEMORY block when it is relevant.
Rules:
- If the memory contains the answer, use it and cite the unit id in square brackets, for example [f2].
- If the memory does not contain the answer, answer from your own knowledge and do not mention memory.
- Never state a fact that is in neither the memory nor your own knowledge.
- Be brief and concrete.

MEMORY
-----
{context}
-----
"""

SYSTEM_REFLECT = """Extract the durable facts from the transcript.
Return a JSON array and nothing else. Each item: {{"fact": "...", "questions": ["...", "..."]}}.
Rules:
- One atomic fact per item, in the user's own terms.
- Two to four questions that the fact would be asked as, in the first person.
- Skip anything transient, anything the assistant said, and anything obvious.
- Return [] if the transcript holds nothing durable.

TRANSCRIPT
-----
{transcript}
-----
"""


class LLMUnavailable(RuntimeError):
    pass





class HttpLLM:
    """Any OpenAI-compatible chat endpoint: llama.cpp's llama-server, vLLM,
    Ollama's OpenAI shim, LM Studio."""

    def __init__(self, base_url, model, api_key=None, temperature=0.2,
                 max_tokens=400, timeout=180):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def chat(self, messages, task="recall", **kw):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.base_url + "/chat/completions"
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.load(resp)
        except urllib.error.URLError as exc:
            raise LLMUnavailable(f"cannot reach {url}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LLMUnavailable(f"{url} did not return JSON: {exc}") from exc
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMUnavailable(f"unexpected response shape from {url}: {exc}") from exc


class StubLLM:
    """A deterministic offline stand-in. It proves the wiring and the store
    behave; it proves nothing about answer quality."""

    def __init__(self):
        self.calls = 0

    def chat(self, messages, task="recall", **kw):
        self.calls += 1
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if task == "reflect":
            return self._reflect(system)
        return self._recall(system, user)

    @staticmethod
    def _block(system, marker):
        """The text between the first and second rule after the marker."""
        if marker not in system:
            return ""
        body = system.split(marker, 1)[1]
        parts = body.split("-----")
        return parts[1].strip() if len(parts) > 1 else ""

    def _recall(self, system, user):
        block = self._block(system, "MEMORY")
        query = set(tokenize(user))
        best, best_score, best_id = None, 0.0, ""
        for line in block.splitlines():
            if not line.startswith("["):
                continue
            uid, _, content = line.partition("]")
            uid = uid.lstrip("[").strip()
            score = len(query & set(tokenize(content)))
            if score > best_score:
                best, best_score, best_id = content.strip(), score, uid
        if best is None or best_score == 0:
            return "I do not have that in memory."
        return f"{best} [{best_id}]"

    def _reflect(self, system):
        transcript = self._block(system, "TRANSCRIPT")
        facts = []
        for line in transcript.splitlines():
            if not line.startswith("user:"):
                continue
            content = line[len("user:"):].strip()
            if len(content) < 12:
                continue
            strong = [w for w in tokenize(content)
                      if len(w) > 3 and w not in STOPWORDS and w not in WEAK_WORDS]
            key = max(strong, key=len) if strong else content[:12]
            facts.append({"fact": f"the user said: {content}",
                          "questions": [f"what did the user say about {key}",
                                        f"what is the user's {key}"]})
        return json.dumps(facts)


class MemoryAgent:
    def __init__(self, store, llm, embedder, cfg, user_id=DEFAULT_USER,
                 session="session-local"):
        self.store = store
        self.llm = llm
        self.embedder = embedder
        self.cfg = cfg
        self.user_id = user_id
        self.session = session

    # ---- conversation --------------------------------------------------------
    def ask(self, text: str) -> dict:
        assistant = Assistant(self.store, self.embedder, self.user_id, [], None, 0.0, self.cfg)
        cands = assistant.candidates(text)
        context = "\n".join(f"[{c['id']}] {c['content']}" for c in cands)
        messages = [
            {"role": "system", "content": SYSTEM_RECALL.format(context=context or "(nothing)")},
            {"role": "user", "content": text},
        ]
        answer = self.llm.chat(messages, task="recall")

        strong = [w for w in tokenize(text)
                  if len(w) > 3 and w not in STOPWORDS and w not in WEAK_WORDS]
        key = max(strong, key=len) if strong else "session"
        self.store.add_unit(
            user_id=self.user_id, kind="episode", scope="user",
            content=f"user: {text}\nassistant: {answer}",
            question_forms=[f"what did we discuss about {key}"],
            source_kind="conversation", source_ref=self.session,
            source_trust=95, confidence=0.8)
        for c in cands:
            self.store.conn.execute(
                "update memory_unit set access_count=access_count+1, last_accessed=? where id=?",
                (utcnow(), c["id"]))
        self.store.conn.commit()
        return {"answer": answer, "sources": [c["id"] for c in cands],
                "from_memory": bool(cands)}

    # ---- the nightly pass ----------------------------------------------------
    def reflect(self) -> list[str]:
        rows = self.store.conn.execute(
            """select e.* from memory_unit e
               where e.user_id=? and e.kind='episode'
                 and not exists (select 1 from unit_provenance p
                                 where p.src_unit = e.id and p.role='extracted_from')
               order by e.created_at""", (self.user_id,)).fetchall()
        if not rows:
            return []
        transcript = "\n".join(r["content"] for r in rows)
        messages = [
            {"role": "system", "content": SYSTEM_REFLECT.format(transcript=transcript)},
            {"role": "user", "content": "extract the durable facts"},
        ]
        raw = self.llm.chat(messages, task="reflect")
        try:
            items = json.loads(raw)
        except json.JSONDecodeError:
            return []
        written = []
        for row in rows:
            for item in items:
                fact = str(item.get("fact", "")).strip()
                questions = [str(q).strip() for q in item.get("questions", []) if str(q).strip()]
                if not fact or not questions:
                    continue
                uid = self.store.add_unit(
                    user_id=self.user_id, kind="fact", scope="user", content=fact,
                    question_forms=questions, source_kind="model",
                    source_ref=self.session, source_trust=row["source_trust"],
                    confidence=0.7,
                    provenance=[(row["id"], "extracted_from", self.session)])
                written.append(uid)
        dark = unreachable_units(self.store, self.embedder, self.user_id, self.cfg)
        if dark:
            print(f"WARNING: {len(dark)} unit(s) are unreachable by their own question forms:")
            for d in dark:
                print(f"  {d['id'][:8]}  {d['reason']}  |  {d['content']}")
        skewed = misaligned_forms(self.store, self.user_id)
        if skewed:
            print(f"WARNING: {len(skewed)} question form(s) are not about their fact:")
            for d in skewed:
                print(f"  {d['id'][:8]}  form={d['form']!r}  fact={d['content']!r}")
        return written

    # ---- erasure -------------------------------------------------------------
    def forget(self, text: str) -> list:
        """Delete every unit that matches this text. Returns what was removed.

        Erasure is complete in the store. It is NOT complete in an adapter that
        was trained on the unit: the weights still hold it, and only a retrain
        or a rollback removes it from there.
        """
        removed = []
        for unit in self.store.find_units(self.user_id, text):
            if self.store.forget(unit["id"], reason="user request"):
                removed.append(unit["id"])
        return removed

    # ---- consolidation -------------------------------------------------------
    def consolidate(self):
        gold = {r["id"]: r["content"] for r in self.store.conn.execute(
            "select id, content from memory_unit where user_id=?", (self.user_id,))}
        return run_consolidation(
            self.store, user_id=self.user_id, scopes=SCOPES, cfg=self.cfg,
            embedder=self.embedder, base_answers=[], probes=[], gold=gold,
            general_probes=[], adapter_dir="adapters", holdout=True)

    def status(self) -> dict:
        s = self.store.stats(self.user_id)
        active = self.store.active_adapter(self.user_id, "user")
        s["active_adapter"] = active["id"] if active else None
        s["episodes"] = self.store.conn.execute(
            "select count(*) from memory_unit where user_id=? and kind='episode'",
            (self.user_id,)).fetchone()[0]
        return s


def build(args):
    embedder = HashingEmbedder(dim=512)
    store = MemoryStore(args.db, embed_fn=embedder)
    if args.stub:
        llm = StubLLM()
    else:
        if not args.base_url:
            raise SystemExit("either --base-url or --stub is required")
        llm = HttpLLM(args.base_url, args.model, api_key=args.api_key,
                      temperature=args.temperature)
    return MemoryAgent(store, llm, embedder, Config(), args.user)


def main():
    p = argparse.ArgumentParser(description="local conversational agent over the Mnemosyne store")
    p.add_argument("command", nargs="?", default="chat",
                   choices=["chat", "reflect", "consolidate", "status", "forget"])
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--user", default=DEFAULT_USER)
    p.add_argument("--base-url", default=os.environ.get("MNEMOSYNE_BASE_URL"))
    p.add_argument("--model", default=os.environ.get("MNEMOSYNE_MODEL", "local"))
    p.add_argument("--api-key", default=os.environ.get("MNEMOSYNE_API_KEY"))
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--stub", action="store_true")
    p.add_argument("--once", help="ask one question and exit")
    args = p.parse_args()

    agent = build(args)

    if args.command == "status":
        print(json.dumps(agent.status(), indent=2))
        return 0

    if args.command == "reflect":
        written = agent.reflect()
        print(f"reflected {len(written)} fact(s) from the transcript")
        for uid in written:
            print(f"  {uid}: {agent.store.get(uid)['content']}")
        return 0

    if args.command == "forget":
        if not args.once:
            raise SystemExit("forget needs --once <text>")
        matches = agent.store.find_units(agent.user_id, args.once)
        if not matches:
            print(f"nothing in the store matches {args.once!r}")
            return 0
        for m in matches:
            print(f"  will delete {m['id'][:8]}  {m['content'][:60]}")
        removed = agent.forget(args.once)
        print(f"deleted {len(removed)} unit(s)")
        for t in agent.store.tombstones(agent.user_id):
            print(f"  tombstone {t['id'][:8]}  unit {t['unit_id'][:8]}  "
                  f"hash {t['content_hash']}  {t['deleted_at']}")
        if agent.store.active_adapter(agent.user_id, "user"):
            print("NOTE: the active adapter was trained before this deletion and still")
            print("      holds the forgotten content. Retrain or roll it back to")
            print("      complete the erasure.")
        return 0

    if args.command == "consolidate":
        outcome = agent.consolidate()
        for g in outcome.gates:
            print(f"[{'PASS' if g.passed else 'FAIL'}] {g.name:24} {g.detail}")
        print(f"promoted={outcome.promoted} rate={outcome.metrics['consolidation_rate']} "
              f"floor={outcome.metrics['acc_floor']} consolidated={outcome.metrics['acc_consolidated']}")
        return 0 if outcome.promoted else 1

    if args.once:
        out = agent.ask(args.once)
        print(out["answer"])
        if out["sources"]:
            print("sources: " + ", ".join(out["sources"]))
        return 0

    print("Type a question, or 'quit'. The agent remembers what you tell it.")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in ("quit", "exit", ":q"):
            break
        try:
            out = agent.ask(line)
        except LLMUnavailable as exc:
            print(f"model unavailable: {exc}")
            continue
        print(f"bot> {out['answer']}")
        if out["sources"]:
            print(f"     (from memory: {', '.join(out['sources'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
