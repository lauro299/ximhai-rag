import unittest

from ximhai.ingestion.build_index import (
    assign_page_ranges,
    chunk_entry,
    detect_fase,
    is_low_quality,
    load_pages,
    parse_indice,
)


class IngestionTests(unittest.TestCase):
    def test_parse_indice_auto_detects_end_without_hardcoded_page(self) -> None:
        sample_md = (
            "<!-- fuente: 001.jpg -->\n"
            "# Portada\n\n"
            "<!-- fuente: 006.jpg -->\n"
            "# Índice\n"
            "**Lenguajes** ... 12\n"
            "- Proyecto Uno ... 18\n"
            "- Proyecto Dos ... 30\n"
            "**Saberes y pensamiento científico** ... 40\n"
            "- Proyecto Tres ... 42\n\n"
            "<!-- fuente: 012.jpg -->\n"
            "# Lenguajes\n"
            "Divisor del campo formativo.\n\n"
            "<!-- fuente: 018.jpg -->\n"
            "# Proyecto Uno\n"
            "Texto real del proyecto uno.\n"
        )
        entries = parse_indice(sample_md)
        self.assertEqual([e.title for e in entries], [
            "Lenguajes",
            "Proyecto Uno",
            "Proyecto Dos",
            "Saberes y pensamiento científico",
            "Proyecto Tres",
        ])
        self.assertEqual(entries[1].campo_formativo, "Lenguajes")
        self.assertEqual(entries[4].campo_formativo, "Saberes y pensamiento científico")

        ranged = assign_page_ranges(entries, last_page=50, indice_page=6)
        self.assertEqual(ranged[0].title, "Portada y presentación")
        self.assertEqual((ranged[0].page_start, ranged[0].page_end), (0, 5))
        self.assertEqual(ranged[1].kind, "indice")
        self.assertEqual((ranged[1].page_start, ranged[1].page_end), (6, 11))
        self.assertEqual(ranged[-1].page_end, 50)

    def test_detect_fase_all_three_schemes_and_slack_guard(self) -> None:
        # Lenguajes
        self.assertEqual(detect_fase("## Identificación"), "Identificación")
        self.assertEqual(detect_fase("**Recuperación**"), "Recuperación")
        # Indagación científica
        self.assertEqual(detect_fase("# 1. Sensibilización"), "Sensibilización")
        self.assertEqual(
            detect_fase("## Construcción y/o comprobación"),
            "Construcción y comprobación",
        )
        # Sociocrítico
        self.assertEqual(detect_fase("**Problemática**"), "Problemática")
        self.assertEqual(detect_fase("## Registro de la experiencia"), "Registro de experiencia")
        # Long project title containing "comunicación" must NOT trigger phase
        self.assertIsNone(
            detect_fase("# Colaboración, comunicación y satisfacción en el logro de metas comunes")
        )
        # Inline bold paragraph must NOT be treated as a heading
        self.assertIsNone(detect_fase("**Nota:** recuerda revisar el cuaderno."))

    def test_is_low_quality(self) -> None:
        self.assertTrue(is_low_quality(""))
        self.assertTrue(is_low_quality("- - - 123 456"))
        self.assertFalse(is_low_quality("Texto educativo claro sobre biodiversidad local."))

    def test_load_pages_and_chunk_entry(self) -> None:
        md = (
            "<!-- fuente: 010.jpg -->\n"
            "## Sensibilización\n\n"
            "Esta es una oración introductoria sobre el cuidado del agua en la comunidad.\n\n"
            "<!-- fuente: 011.jpg -->\n"
            "## Autorreflexión\n\n"
            "Reflexiona sobre lo aprendido y comparte tus conclusiones en el aula."
        )
        pages = dict(load_pages(md))
        entry = assign_page_ranges(
            parse_indice(
                "<!-- fuente: 001.jpg -->\n# Índice\n- Agua ... 10\n<!-- fuente: 010.jpg -->\nAgua"
            ),
            last_page=11,
            indice_page=1,
        )[-1]
        chunks = chunk_entry(entry, pages)
        self.assertEqual(len(chunks), 1)
        self.assertEqual((chunks[0].page_start, chunks[0].page_end), (10, 11))
        self.assertIn(chunks[0].fase, {"Sensibilización", "Autorreflexión"})


if __name__ == "__main__":
    unittest.main()
