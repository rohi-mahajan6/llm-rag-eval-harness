from pathlib import Path

import pytest

from rag.config import CHUNK_OVERLAP, CHUNK_WORDS
from rag.corpus import chunk_documents, chunk_text, load_documents

REPO_DOCS = Path(__file__).resolve().parent.parent / "docs"


def words(n):
    return " ".join(f"w{i}" for i in range(n))


def test_text_shorter_than_one_chunk_stays_whole():
    assert chunk_text(words(5), size=10, overlap=2) == [words(5)]


def test_windows_overlap_by_the_given_number_of_words():
    chunks = chunk_text(words(10), size=4, overlap=1)

    assert chunks == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]


def test_last_window_is_not_repeated_when_text_ends_exactly_at_a_boundary():
    assert chunk_text(words(8), size=4, overlap=0) == ["w0 w1 w2 w3", "w4 w5 w6 w7"]


def test_every_word_lands_in_some_chunk():
    chunks = chunk_text(words(103), size=20, overlap=5)

    assert set(" ".join(chunks).split()) == set(words(103).split())


def test_line_breaks_become_single_spaces():
    assert chunk_text("one\n\ntwo   three\n", size=10, overlap=0) == ["one two three"]


def test_empty_text_gives_no_chunks():
    assert chunk_text("  \n ", size=10, overlap=2) == []


@pytest.mark.parametrize("size, overlap", [(0, 0), (5, 5), (5, -1)])
def test_invalid_size_or_overlap_is_rejected(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("a b c", size=size, overlap=overlap)


def test_document_id_is_the_file_name_and_title_is_the_heading(tmp_path):
    (tmp_path / "cards-debit.md").write_text("# Debit card\n\nDaily limit is $500.\n", encoding="utf-8")

    [doc] = load_documents(tmp_path)

    assert (doc.doc_id, doc.title, doc.text) == ("cards-debit", "Debit card", "Daily limit is $500.")


def test_document_without_a_title_line_is_rejected(tmp_path):
    (tmp_path / "x.md").write_text("no heading\n", encoding="utf-8")

    with pytest.raises(ValueError, match="title"):
        load_documents(tmp_path)


def test_document_with_an_invalid_id_is_rejected(tmp_path):
    (tmp_path / "Bad Name.md").write_text("# T\n\nbody\n", encoding="utf-8")

    with pytest.raises(ValueError, match="doc ids"):
        load_documents(tmp_path)


def test_chunk_ids_are_doc_id_and_position(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\n" + words(10), encoding="utf-8")

    chunks = chunk_documents(load_documents(tmp_path), size=4, overlap=0)

    assert [c.chunk_id for c in chunks] == ["a#0", "a#1", "a#2"]
    assert {c.doc_id for c in chunks} == {"a"}


def test_the_bank_faq_corpus_loads_with_the_default_chunk_settings():
    docs = load_documents(REPO_DOCS)
    chunks = chunk_documents(docs, CHUNK_WORDS, CHUNK_OVERLAP)

    assert 15 <= len(docs) <= 20
    assert {c.doc_id for c in chunks} == {d.doc_id for d in docs}
    assert max(len(c.text.split()) for c in chunks) <= CHUNK_WORDS
