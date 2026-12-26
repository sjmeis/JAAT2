# Copyright 2026 Stephen Meisenbacher
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

class PersistentMatchCache:
    def __init__(self, db_path: str | Path, read_only: bool = False):
        self.db_path = Path(db_path)
        self.read_only = read_only
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        uri = f"file:{self.db_path}?mode=ro" if read_only else str(self.db_path)
        self.conn = sqlite3.connect(uri, uri=read_only, timeout=60.0)
        if not read_only:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
            self.conn.execute("PRAGMA busy_timeout=60000;")
            self._init_tables()

    def _init_tables(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS rewrite_cache (
                text TEXT PRIMARY KEY,
                val  TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ce_cache (
                tax  TEXT NOT NULL,
                text TEXT NOT NULL,
                val  TEXT NOT NULL,
                PRIMARY KEY (tax, text)
            );
            CREATE TABLE IF NOT EXISTS nli_cache (
                tax     TEXT NOT NULL,
                text    TEXT NOT NULL,
                tax_idx INTEGER NOT NULL,
                val     TEXT NOT NULL,
                PRIMARY KEY (tax, text, tax_idx)
            );
            """
        )
        self.conn.commit()

    # ---- Rewrite cache ----
    def get_rewrites(self, texts: Iterable[str]) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        items = list(texts)
        for i in range(0, len(items), 900):
            batch = items[i : i + 900]
            q = ",".join("?" * len(batch))
            for k, v in self.conn.execute(
                f"SELECT text, val FROM rewrite_cache WHERE text IN ({q})", batch
            ):
                out[k] = json.loads(v)
        return out

    def put_rewrites(self, mapping: Dict[str, List[str]]) -> None:
        if self.read_only or not mapping:
            return
        self.conn.executemany(
            "INSERT OR IGNORE INTO rewrite_cache (text, val) VALUES (?, ?)",
            [(k, json.dumps(v)) for k, v in mapping.items()],
        )
        self.conn.commit()

    # ---- Cross-Encoder cache ----
    def get_ce(self, tax: str, texts: Iterable[str]) -> Dict[str, List[Tuple[int, float]]]:
        out: Dict[str, List[Tuple[int, float]]] = {}
        items = list(texts)
        for i in range(0, len(items), 900):
            batch = items[i : i + 900]
            q = ",".join("?" * len(batch))
            for k, v in self.conn.execute(
                f"SELECT text, val FROM ce_cache WHERE tax = ? AND text IN ({q})",
                [tax, *batch],
            ):
                out[k] = [tuple(pair) for pair in json.loads(v)]
        return out

    def put_ce(self, tax: str, mapping: Dict[str, List[Tuple[int, float]]]) -> None:
        if self.read_only or not mapping:
            return
        self.conn.executemany(
            "INSERT OR IGNORE INTO ce_cache (tax, text, val) VALUES (?, ?, ?)",
            [(tax, k, json.dumps(v)) for k, v in mapping.items()],
        )
        self.conn.commit()

    # ---- NLI cache ----
    def get_nli(self, tax: str, keys: Iterable[Tuple[str, int]]) -> Dict[Tuple[str, int], Dict[str, Any]]:
        out: Dict[Tuple[str, int], Dict[str, Any]] = {}
        # Deduplicate text lookups per query batch
        items = list(keys)
        if not items:
            return out
        unique_texts = list({t for t, _ in items})
        wanted = set(items)
        for i in range(0, len(unique_texts), 900):
            batch = unique_texts[i : i + 900]
            q = ",".join("?" * len(batch))
            for t, t_idx, v in self.conn.execute(
                f"SELECT text, tax_idx, val FROM nli_cache WHERE tax = ? AND text IN ({q})",
                [tax, *batch],
            ):
                if (t, t_idx) in wanted:
                    out[(t, t_idx)] = json.loads(v)
        return out

    def put_nli(self, tax: str, mapping: Dict[Tuple[str, int], Dict[str, Any]]) -> None:
        if self.read_only or not mapping:
            return
        self.conn.executemany(
            "INSERT OR IGNORE INTO nli_cache (tax, text, tax_idx, val) VALUES (?, ?, ?, ?)",
            [(tax, t, t_idx, json.dumps(v)) for (t, t_idx), v in mapping.items()],
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()