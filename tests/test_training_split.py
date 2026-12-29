import sqlite3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.build_finetune_dataset import build_pairs, split_pairs  # noqa: E402


class TrainingSplitTests(unittest.TestCase):
    def test_grouped_split_has_zero_passage_leakage_and_dynamic_curated(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.executescript(
            """
            CREATE TABLE proyecto (id INTEGER PRIMARY KEY, title TEXT NOT NULL);
            CREATE TABLE chunk (id INTEGER PRIMARY KEY, proyecto_id INTEGER, fase TEXT, text TEXT);
            INSERT INTO proyecto VALUES (1, 'Proyecto Alfa'), (2, 'Proyecto Beta'), (3, 'Proyecto Gamma');
            INSERT INTO chunk VALUES
                (100, 1, 'Identificación', 'Texto único del proyecto alfa sobre lectura especial.'),
                (200, 2, 'Recuperación', 'Texto único del proyecto beta sobre ecosistemas.'),
                (300, 3, 'Sensibilización', 'Texto único del proyecto gamma sobre salud comunitaria.');
            """
        )
        curated = [
            {"queries": ["qué es lectura especial?"], "text_match": "lectura especial", "window": 0}
        ]
        pairs = build_pairs(conn, curated_cases=curated)
        conn.close()

        train, eval_ = split_pairs(pairs, eval_fraction=0.34, seed=42, split_mode="group")
        train_texts = {p["text"] for p in train}
        eval_texts = {p["text"] for p in eval_}
        self.assertTrue(len(train) > 0 and len(eval_) > 0)
        self.assertEqual(train_texts & eval_texts, set())


if __name__ == "__main__":
    unittest.main()
