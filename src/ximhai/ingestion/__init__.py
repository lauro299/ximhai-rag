"""Offline ingestion pipeline: VLM transcription and structured indexing."""

from ximhai.ingestion.build_index import (
    FASE_ALIASES,
    FASE_MATCH_SLACK,
    FASE_NAMES,
    Chunk,
    IndexEntry,
    assign_page_ranges,
    build_database,
    chunk_entry,
    detect_fase,
    is_low_quality,
    load_pages,
    match_heading,
    parse_indice,
    split_paragraphs,
    strip_heading_markup,
    units_for_page,
)

__all__ = [
    "Chunk",
    "FASE_ALIASES",
    "FASE_MATCH_SLACK",
    "FASE_NAMES",
    "IndexEntry",
    "assign_page_ranges",
    "build_database",
    "chunk_entry",
    "detect_fase",
    "is_low_quality",
    "load_pages",
    "match_heading",
    "parse_indice",
    "split_paragraphs",
    "strip_heading_markup",
    "units_for_page",
]
