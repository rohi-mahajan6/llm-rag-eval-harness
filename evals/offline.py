"""Deterministic stand-ins for the two models, for running the eval in CI without Ollama.

They are not a chatbot. They exist so CI can run the real chunking, ChromaDB retrieval,
prompt building, API and metrics code on every push, and fail when a change to that code
lowers the scores. They depend on the code under test on purpose:

- HashEmbedder: bag-of-words feature hashing. Retrieval quality depends on chunking and
  top-k exactly as with a real embedding model.
- ExtractiveChat: reads the prompt it is given. It takes the refusal sentence from the
  system prompt, the context lines and the question from the user message, and answers
  with the context sentences that share the most words with the question, cited as
  [doc-id]. If the prompt loses its context or its refusal sentence, the answers get worse.
"""

import math
import re
import zlib

DIMENSIONS = 1024
# Function words carry no topic, so they are left out of both the embedding and the
# question-sentence overlap.
STOPWORDS = frozenset("""
a an and are as at be by can do does for from has have how i if in is it its my of on or
the their this to what when which with you your much many any per our me there will
""".split())
# A sentence must share at least this share of the question's words (and at least 2
# words) to be used; otherwise the stand-in refuses.
MIN_OVERLAP = 0.4

CONTEXT_LINE = re.compile(r"^\[([a-z0-9]+(?:-[a-z0-9]+)*)\] (.+)$")
REFUSAL_IN_PROMPT = re.compile(r'reply exactly: "(.+?)"', re.DOTALL)
# a sentence ends at . ! or ? followed by a capital, digit or $, but not after "a.m."/"p.m."
SENTENCE_END = re.compile(r"(?<![ap]\.m\.)(?<=[.!?])\s+(?=[A-Z0-9$])")


def words(text):
    out = []
    for w in re.findall(r"[a-z0-9$%]+(?:[.,][0-9]+)*", text.lower()):
        if w in STOPWORDS:
            continue
        out.append(_stem(w))
    return out


def _stem(w):
    """Crude suffix stripping so "opening" matches "open" and "limits" matches "limit"."""
    for suffix in ("ing", "ed"):
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            return w[:-len(suffix)]
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


class HashEmbedder:
    name = "offline-hash-embed"

    def _vector(self, text):
        v = [0.0] * DIMENSIONS
        for w in words(text):
            v[zlib.crc32(w.encode()) % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


class ExtractiveChat:
    name = "offline-extractive"

    def complete(self, system, user):
        refusal = REFUSAL_IN_PROMPT.search(system)
        refusal = " ".join(refusal.group(1).split()) if refusal else "I don't know."
        question, sentences = "", []
        for line in user.splitlines():
            if line.startswith("Question: "):
                question = line[len("Question: "):]
            m = CONTEXT_LINE.match(line)
            if m:
                sentences += [(m.group(1), s) for s in SENTENCE_END.split(m.group(2))]
        q = set(words(question))
        if not q:
            return refusal
        scored = []
        for position, (doc_id, sentence) in enumerate(sentences):
            shared = len(q & set(words(sentence)))
            if shared >= 2 and shared / len(q) >= MIN_OVERLAP:
                scored.append((-shared, position, doc_id, sentence))
        if not scored:
            return refusal
        picked, seen = [], set()
        for _, _, doc_id, sentence in sorted(scored):
            if sentence not in seen:
                seen.add(sentence)
                picked.append(f"{sentence} [{doc_id}]")
            if len(picked) == 2:
                break
        return " ".join(picked)
