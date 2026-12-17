"""Quiz logic: weighted random specimens, distractors, answer statistics in SQLite.

Entries answered wrongly are shown more often: weight = (1 + 2*wrong) / (1 + right), and entries
never asked get a bonus so the whole catalog gets covered.
"""

from __future__ import annotations

import random
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .catalog import Catalog, Entry


@dataclass
class Question:
    entry: Entry
    image: str  # absolute path of the photo shown
    options: list[Entry]  # includes the right answer, shuffled


class QuizStats:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS answers (ts REAL, entry_id TEXT, chosen_id TEXT, correct INTEGER, kind TEXT)"
        )
        self.db.commit()

    def record(self, entry_id: str, chosen_id: str, kind: str = "") -> bool:
        ok = entry_id == chosen_id
        self.db.execute("INSERT INTO answers VALUES (?,?,?,?,?)", (time.time(), entry_id, chosen_id, int(ok), kind))
        self.db.commit()
        return ok

    def counts(self) -> dict[str, tuple[int, int]]:
        """entry_id -> (right, wrong)."""
        out: dict[str, tuple[int, int]] = {}
        for eid, right, wrong in self.db.execute(
            "SELECT entry_id, SUM(correct), SUM(1-correct) FROM answers GROUP BY entry_id"
        ):
            out[eid] = (int(right or 0), int(wrong or 0))
        return out

    def most_missed(self, n: int = 10) -> list[tuple[str, int, int]]:
        rows = self.db.execute(
            "SELECT entry_id, SUM(1-correct) AS w, COUNT(*) FROM answers GROUP BY entry_id HAVING w > 0 "
            "ORDER BY w DESC, COUNT(*) DESC LIMIT ?",
            (n,),
        ).fetchall()
        return [(r[0], int(r[1]), int(r[2])) for r in rows]

    def totals(self) -> tuple[int, int]:
        r = self.db.execute("SELECT COUNT(*), COALESCE(SUM(correct),0) FROM answers").fetchone()
        return int(r[0]), int(r[1])

    def close(self) -> None:
        self.db.close()


def weight(right: int, wrong: int, asked: bool) -> float:
    if not asked:
        return 1.5
    return (1.0 + 2.0 * wrong) / (1.0 + right)


class Quiz:
    def __init__(self, catalog: Catalog, stats: QuizStats, kind: str = "both", n_options: int = 4,
                 rng: random.Random | None = None, embeddings: dict[str, np.ndarray] | None = None):
        self.catalog = catalog
        self.stats = stats
        self.kind = kind
        self.n_options = n_options
        self.rng = rng or random.Random()
        self.embeddings = embeddings  # optional entry -> mean embedding, for similar-looking distractors

    def pool(self) -> list[Entry]:
        return [e for e in self.catalog.of_kind(self.kind) if e.images]

    def weights(self, pool: list[Entry]) -> list[float]:
        c = self.stats.counts()
        return [weight(*c.get(e.id, (0, 0)), asked=e.id in c) for e in pool]

    def next_question(self) -> Question:
        pool = self.pool()
        entry = self.rng.choices(pool, weights=self.weights(pool), k=1)[0]
        img = self.rng.choice(entry.images)
        same_kind = [e for e in pool if e.kind == entry.kind and e.id != entry.id and e.title != entry.title]
        if self.embeddings and entry.id in self.embeddings:
            v = self.embeddings[entry.id]
            ranked = sorted(same_kind, key=lambda e: -float(v @ self.embeddings[e.id]) if e.id in self.embeddings else 0)
            near = ranked[: max(self.n_options * 2, 6)]
            distractors = self.rng.sample(near, min(self.n_options - 1, len(near)))
        else:
            distractors = self.rng.sample(same_kind, min(self.n_options - 1, len(same_kind)))
        options = [entry, *distractors]
        self.rng.shuffle(options)
        return Question(entry, str(self.catalog.image_path(img)), options)

    def answer(self, q: Question, chosen: Entry) -> bool:
        return self.stats.record(q.entry.id, chosen.id, q.entry.kind)
