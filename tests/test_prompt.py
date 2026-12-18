from rag.prompt import REFUSAL, SYSTEM_PROMPT, build_prompt, build_user_message, is_refusal
from rag.store import Retrieved


def retrieved(doc_id, text):
    return Retrieved(f"{doc_id}#0", doc_id, doc_id, text, 0.1)


def test_each_retrieved_chunk_is_one_context_line_tagged_with_its_doc_id():
    message = build_user_message("What is the wire fee?", [
        retrieved("transfers-wire", "An outgoing domestic wire costs $25."),
        retrieved("fees-other", "A cashier's check costs $10."),
    ])

    assert message.splitlines() == [
        "Context:",
        "[transfers-wire] An outgoing domestic wire costs $25.",
        "[fees-other] A cashier's check costs $10.",
        "",
        "Question: What is the wire fee?",
    ]


def test_no_retrieved_chunks_is_stated_in_the_context():
    assert "(no documents found)" in build_user_message("q", [])


def test_question_whitespace_is_trimmed():
    assert build_user_message("  hi  \n", []).endswith("Question: hi")


def test_system_prompt_requires_grounding_citations_and_the_exact_refusal():
    system, _ = build_prompt("q", [])

    assert system == SYSTEM_PROMPT
    assert "Answer only from the context documents" in system
    assert "cite the context line it came from by copying the id in square brackets" in system
    assert "Do not include links" in system
    assert f'reply exactly: "{REFUSAL}"' in system


def test_refusal_is_detected_case_and_whitespace_insensitively():
    assert is_refusal(REFUSAL)
    assert is_refusal("  i can only answer questions\nabout Example Bank accounts.")
    assert not is_refusal("The ATM limit is $500. [cards-debit]")
