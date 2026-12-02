import pathlib

root = pathlib.Path("/workspace/mnemosyne")

# --- store: async bridge, and the encoder dimension made explicit ------------
p = root / "store.py"
s = p.read_text()
s = s.replace("import hashlib\nimport json\nimport re\nimport sqlite3\nimport uuid",
              "import asyncio\nimport hashlib\nimport json\nimport re\nimport sqlite3\nimport threading\nimport uuid")

anchor = "@dataclass\nclass Hit:" if "@dataclass\nclass Hit:" in s else "class MemoryStore:"
bridge = '''class AsyncEmbedder:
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


'''
assert anchor in s
s = s.replace(anchor, bridge + anchor)

old_init = '''    def __init__(self, path: str = "memory.db", embed_fn: Callable[[str], np.ndarray] | None = None):
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self.embed = embed_fn or HashingEmbedder()'''
new_init = '''    def __init__(self, path: str = "memory.db", embed_fn: Callable[[str], np.ndarray] | None = None):
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self.embed = embed_fn or HashingEmbedder()
        # the encoder dimension is a property of the encoder, not a setting
        self.embed_dim = int(np.asarray(self.embed("dimension probe")).shape[0])'''
assert old_init in s
s = s.replace(old_init, new_init)
p.write_text(s)
print("store.py: added AsyncEmbedder and embed_dim")

# --- pipeline: the dimension must agree with the encoder --------------------
p = root / "pipeline.py"
s = p.read_text()
old = """        Q = np.stack([self.embedder(e.question) for e in examples]).astype(np.float64)
        A = np.stack([self.embedder(e.answer) for e in examples]).astype(np.float64)"""
new = """        Q = np.stack([self.embedder(e.question) for e in examples]).astype(np.float64)
        A = np.stack([self.embedder(e.answer) for e in examples]).astype(np.float64)
        if Q.shape[1] != self.dim:
            raise ValueError(
                f"encoder dimension {Q.shape[1]} does not match Config.dim {self.dim}. "
                f"Set Config.dim to the encoder's dimension (bge-large is 1024, "
                f"bge-base is 768, the bundled hashing encoder is 256).")"""
assert old in s
s = s.replace(old, new)
p.write_text(s)
print("pipeline.py: the adapter refuses a dimension mismatch")

# --- pyproject: ship every module -----------------------------------------
p = root / "pyproject.toml"
s = p.read_text()
old = 'py-modules = ["store", "selftest", "planner"]'
new = 'py-modules = ["store", "pipeline", "local_agent", "train_adapter", "selftest", "planner", "verify"]'
assert old in s
s = s.replace(old, new)
p.write_text(s)
print("pyproject.toml: pipeline and the scripts are now shipped")
