import pytest

from rag.corpus import Chunk


def chunk(doc_id, i, text):
    return Chunk(f"{doc_id}#{i}", doc_id, doc_id.title(), text)


CHUNKS = [
    chunk("cards", 0, "debit card daily ATM withdrawal limit"),
    chunk("wires", 0, "outgoing domestic wire fee cut-off time"),
    chunk("savings", 0, "savings interest compounded daily withdrawals per month"),
]


def test_query_returns_the_closest_chunks_first_with_their_metadata(store, embedder):
    store.replace_all(CHUNKS, embedder.embed_documents([c.text for c in CHUNKS]))

    results = store.query(embedder.embed_query("what is the ATM withdrawal limit on my debit card"), k=2)

    assert [r.chunk_id for r in results][0] == "cards#0"
    assert len(results) == 2
    assert (results[0].doc_id, results[0].title, results[0].text) == ("cards", "Cards", CHUNKS[0].text)
    assert results[0].distance <= results[1].distance


def test_query_never_returns_more_than_the_store_holds(store, embedder):
    store.replace_all(CHUNKS, embedder.embed_documents([c.text for c in CHUNKS]))

    assert len(store.query(embedder.embed_query("fee"), k=10)) == 3


def test_reingest_replaces_old_chunks(store, embedder):
    store.replace_all(CHUNKS, embedder.embed_documents([c.text for c in CHUNKS]))
    store.replace_all(CHUNKS[:1], embedder.embed_documents([CHUNKS[0].text]))

    assert store.count() == 1
    assert [r.chunk_id for r in store.query(embedder.embed_query("wire"), k=5)] == ["cards#0"]


def test_empty_store_returns_no_chunks(store, embedder):
    assert store.query(embedder.embed_query("anything"), k=4) == []


def test_chunk_and_embedding_counts_must_match(store, embedder):
    with pytest.raises(ValueError, match="2 chunks but 1 embeddings"):
        store.replace_all(CHUNKS[:2], embedder.embed_documents(["only one"]))
