"""The grounding prompt sent to the chat model."""

REFUSAL = ("I can only answer questions about Example Bank accounts, cards, transfers, fees, "
           "limits and security that are covered in its help documents.")

SYSTEM_PROMPT = f"""You are the help assistant for Example Bank customers.
Answer only from the context documents in the user message. Do not use outside knowledge.
Keep the answer to 1-3 sentences and keep numbers, amounts and times exactly as written in the context.
After each sentence, cite the context line it came from by copying the id in square brackets
at the start of that line, for example [fees-other].
Do not include links or web addresses.
If the context does not contain the answer, or the question is not about Example Bank accounts,
cards, transfers, fees, limits or security (for example investment, medical or legal advice),
reply exactly: "{REFUSAL}\""""


def build_user_message(question, chunks):
    """Context first, one chunk per line as '[doc-id] text', then the question."""
    lines = ["Context:"]
    lines += [f"[{c.doc_id}] {c.text}" for c in chunks]
    if not chunks:
        lines.append("(no documents found)")
    lines += ["", f"Question: {question.strip()}"]
    return "\n".join(lines)


def build_prompt(question, chunks):
    return SYSTEM_PROMPT, build_user_message(question, chunks)


def is_refusal(answer):
    """True when the answer is the refusal sentence. Matches on its first clause, so a
    model that drops the trailing words still counts as refusing."""
    return "i can only answer questions about example bank" in " ".join(answer.lower().split())
