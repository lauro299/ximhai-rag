import sqlite3
import tempfile
import unittest
from pathlib import Path

from ximhai.llm.client import LLMResponse
from ximhai.retrieval.store import BookStore, reciprocal_rank_fusion
from ximhai.retrieval.text_utils import (
    NO_ANSWER_PHRASE,
    extract_fase,
    extract_quoted,
    fts_query,
    normalize,
)
from ximhai.retrieval.tools import BookToolbox


class _FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def chat(self, messages, tools=None, max_tokens=300, temperature=0.2) -> LLMResponse:
        text = self._responses[self.calls]
        self.calls += 1
        return LLMResponse(content=text, latency_ms=1.5)


def _create_synthetic_db(path: str) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE campo_formativo (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL
        );
        CREATE TABLE proyecto (
            id INTEGER PRIMARY KEY,
            campo_formativo_id INTEGER REFERENCES campo_formativo(id),
            title TEXT NOT NULL,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL
        );
        CREATE TABLE chunk (
            id INTEGER PRIMARY KEY,
            proyecto_id INTEGER REFERENCES proyecto(id),
            fase TEXT,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL,
            text TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE chunk_fts USING fts5(
            text, content='chunk', content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        );

        INSERT INTO campo_formativo VALUES (1, 'Lenguajes', 10, 40);
        INSERT INTO campo_formativo VALUES (2, 'Saberes', 41, 80);

        INSERT INTO proyecto VALUES (1, 1, 'Cuidemos el idioma', 12, 25);
        INSERT INTO proyecto VALUES (2, 2, 'Agua y biodiversidad', 42, 60);

        INSERT INTO chunk VALUES (1, 1, 'Identificación', 12, 13, 'Lectura Alfa sobre palabras antiguas y cultura.');
        INSERT INTO chunk VALUES (2, 1, 'Recuperación', 14, 15, 'Actividad de diálogo sobre lenguas maternas.');
        INSERT INTO chunk VALUES (3, 2, 'Sensibilización', 42, 43, 'Estudio sobre ecosistemas locales y biodiversidad.');
        INSERT INTO chunk VALUES (4, 2, 'Autorreflexión', 44, 45, 'Conclusiones sobre conservación del agua limpia.');

        INSERT INTO chunk_fts(rowid, text) SELECT id, text FROM chunk;
        """
    )
    conn.commit()
    conn.close()


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmp.name) / "synthetic.db")
        _create_synthetic_db(self.db_path)
        self.store = BookStore(self.db_path, embed_fn=None, load_vec=False)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_text_utils(self) -> None:
        self.assertEqual(normalize("¡Recuperación, 1!"), "recuperacion 1")
        self.assertEqual(
            extract_quoted('muestra la fase "recuperación" del proyecto "Cuidemos el idioma"'),
            "Cuidemos el idioma",
        )
        self.assertEqual(fts_query("¿Cómo cuidar las aulas?"), '"cuidar" OR "aulas"')
        self.assertEqual(extract_fase("muestra la fase sensibilizacion"), "Sensibilización")

    def test_store_structured_and_fts_queries(self) -> None:
        listed = self.store.list_projects(numbered=True)
        self.assertIn("1. Cuidemos el idioma", listed)
        self.assertIn("2. Agua y biodiversidad", listed)

        found = self.store.find_by_title("qué es Cuidemos el idioma?")
        self.assertIsNotNone(found)
        self.assertEqual(found["proyecto_id"], 1)

        lex = self.store.lexical_matches("biodiversidad ecosistemas")
        self.assertEqual(lex[0]["proyecto_id"], 2)

        loc = self.store.describe_quote_location("Lectura Alfa")
        self.assertIn("Cuidemos el idioma", loc)
        self.assertIn("12-13", loc)

        fase_text = self.store.fetch_fase(1, "Recuperación")
        self.assertIn("lenguas maternas", fase_text)

        fases_desc = self.store.describe_proyecto_fases(2)
        self.assertIn("Sensibilización", fases_desc)
        self.assertIn("Autorreflexión", fases_desc)

    def test_toolbox_expands_to_full_on_no_answer(self) -> None:
        llm = _FakeLLM([NO_ANSWER_PHRASE, "El proyecto habla de conservación del agua."])
        toolbox = BookToolbox(store=self.store, llm=llm)
        result = toolbox.run_tool("responder_contenido", {"pregunta": "agua limpia"})
        self.assertEqual(llm.calls, 2)
        self.assertTrue(result.metadata["expanded_full"])
        self.assertIn("conservación del agua", result.text)

    def test_toolbox_deterministic_tools(self) -> None:
        toolbox = BookToolbox(store=self.store, llm=None)
        res = toolbox.run_tool("mostrar_texto_citado", {"entidad": "Cuidemos el idioma", "fase": "Recuperación"})
        self.assertIn("lenguas maternas", res.text)
        self.assertEqual(res.metadata["source"], "fase:Recuperación")

        missing = toolbox.run_tool("buscar_metadato", {"entidad": "Inexistente"})
        self.assertEqual(missing.text, NO_ANSWER_PHRASE)

    def test_reciprocal_rank_fusion_combines_and_breaks_ties(self) -> None:
        # Project 3 appears in both lists (vec #3 + lex #1) -> beats single-list #1
        vec = [
            {"id": 10, "proyecto_id": 1, "proyecto_title": "P1", "campo_title": "C1", "distance": 0.4},
            {"id": 20, "proyecto_id": 2, "proyecto_title": "P2", "campo_title": "C1", "distance": 0.5},
            {"id": 30, "proyecto_id": 3, "proyecto_title": "P3", "campo_title": "C2", "distance": 0.6},
        ]
        lex = [
            {"id": 31, "proyecto_id": 3, "proyecto_title": "P3", "campo_title": "C2", "score": -5.0},
            {"id": 41, "proyecto_id": 4, "proyecto_title": "P4", "campo_title": "C2", "score": -4.0},
        ]
        fused = reciprocal_rank_fusion(vec, lex)
        self.assertEqual(fused[0]["proyecto_id"], 3)
        # Anchor chunk keeps vector hit id (30) instead of lexical hit id (31)
        self.assertEqual(fused[0]["id"], 30)
        self.assertEqual(fused[0]["vector_rank"], 3)
        self.assertEqual(fused[0]["lexical_rank"], 1)

        # Disjoint lists: vector_weight (1.1) > lexical_weight (1.0) breaks #1 tie semantically
        disjoint = reciprocal_rank_fusion(
            [{"id": 10, "proyecto_id": 1, "proyecto_title": "VecOnly", "campo_title": None, "distance": 0.8}],
            [{"id": 20, "proyecto_id": 2, "proyecto_title": "LexOnly", "campo_title": None, "score": -3.0}],
        )
        self.assertEqual([m["proyecto_id"] for m in disjoint], [1, 2])


if __name__ == "__main__":
    unittest.main()
