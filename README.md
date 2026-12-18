# llm-rag-eval-harness

[![CI](https://github.com/rohi-mahajan6/llm-rag-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/rohi-mahajan6/llm-rag-eval-harness/actions/workflows/ci.yml)

A small RAG chatbot over a fictional bank FAQ, and an eval suite that fails the build when answer
quality drops. The bot is a FastAPI service (`POST /ask`) that retrieves FAQ chunks from a local
ChromaDB and answers with a local Ollama model. The eval sends 31 golden questions through
`/ask` and checks retrieval, key facts, grounding, refusals, format and latency against thresholds.

## Results so far

| Check | Result | Evidence |
|---|---|---|
| Real eval: `qwen2.5:3b` + `nomic-embed-text` on a local CPU | PASS. 31 of 31 items. Retrieval hit rate 1.0, key fact recall 0.98, grounded 1.0, refusal accuracy 1.0, false refusals 0.0, format 1.0. Latency p50 2344 ms, p95 3092 ms, max 3132 ms | Local run on 2026-12-18, recorded in `evals/history.jsonl` (commit `237edae-dirty`: the Phase 2 code just before commit `431c310`) |
| Same eval, second run | Same scores. 29 of 31 answers identical; 2 worded differently. Latency p95 2337 ms | Local run on 2026-12-18, not recorded |
| Offline eval (the CI backend) | PASS. 26 of 31 items. Retrieval 1.0, fact recall 0.84, grounded 1.0, refusal 0.8333, false refusals 0.04, format 1.0 | `python -m evals.run --backend offline`; same scores in [CI run 50300484927](https://github.com/rohi-mahajan6/llm-rag-eval-harness/actions/runs/50300484927) on main |
| Planted regression: 10-word chunks | Eval FAIL on both backends. Fact recall 0.48 offline, 0.70 real (limits 0.75, 0.9) | Branch `planted/bad-chunk-size`, local runs. [CI run 50301022440](https://github.com/rohi-mahajan6/llm-rag-eval-harness/actions/runs/50301022440): eval job FAIL on fact recall 0.48; unit tests 1 failed (the offline eval test) |
| Planted regression: refusal instruction removed | Eval FAIL on both backends. Refusal accuracy 0.0 offline and real; real format 0.871 | Branch `planted/broken-prompt`, local runs. [CI run 50301043625](https://github.com/rohi-mahajan6/llm-rag-eval-harness/actions/runs/50301043625): eval job FAIL on refusal accuracy 0.0; unit tests 3 failed |
| Planted regression: retrieval skips the closest chunk | Eval FAIL on both backends. Retrieval 0.68 offline, 0.64 real; fact recall 0.30 and 0.34 | Branch `planted/wrong-top-k`, local runs. [CI run 50301064129](https://github.com/rohi-mahajan6/llm-rag-eval-harness/actions/runs/50301064129): eval job FAIL on retrieval 0.68, fact recall 0.3, false refusals 0.4; unit tests 6 failed |
| Unit tests | 92 tests: 91 pass and 1 skips without Ollama; all 92 pass with Ollama running | `pytest` on Python 3.12.16. [CI run 50300484927](https://github.com/rohi-mahajan6/llm-rag-eval-harness/actions/runs/50300484927) on main: 92 run, 0 failed, 1 skipped |
| Score page | Latest offline run on main and the recorded real runs | [rohi-mahajan6.github.io/llm-rag-eval-harness](https://rohi-mahajan6.github.io/llm-rag-eval-harness/), deployed by [CI run 50300484927](https://github.com/rohi-mahajan6/llm-rag-eval-harness/actions/runs/50300484927) |

The real model gets every golden question right, so the real eval shows the gate passes for a good
build. The planted branches show it fails for a bad one: each change breaks a metric past its
threshold on both backends.

## Run it

Needs Docker. For the real models, also Ollama with `ollama pull qwen2.5:3b` and
`ollama pull nomic-embed-text`. From the repo root, in PowerShell:

```powershell
docker run --rm -e OLLAMA_URL=http://host.docker.internal:11434 -v "${PWD}:/app" -w /app python:3.12.16-slim sh -c "pip install -q -r requirements.txt && python -m evals.run --backend ollama"
```

Without Ollama, use `--backend offline` (the CI backend). Reports go to `reports/eval-<backend>.html`
and `.json`. Add `--record` to append the scores to `evals/history.jsonl`, which the score page shows
as a trend.

The chatbot on its own, with Python 3.12:

```
pip install -r requirements.txt
python -m rag check                # are Ollama and both models there?
python -m rag ingest               # chunk docs/, embed, store in data/chroma
python -m rag serve                # POST http://127.0.0.1:8000/ask {"question": "..."}
```

`POST /ask` returns `answer`, `refused`, `sources` (doc id, chunk id, title, distance, closest
first), `latency_ms`, `chat_model` and `embed_model`. Tests: `pip install -r requirements-dev.txt`
and `python -m pytest`.

## Architecture

```mermaid
flowchart LR
    docs[docs/*.md<br/>20 FAQ pages] --> chunk[chunk<br/>60 words, 15 overlap]
    chunk --> embed[Embedder]
    embed --> chroma[(ChromaDB<br/>local)]
    q[POST /ask] --> qembed[Embedder]
    qembed --> chroma
    chroma -->|top 4 chunks| prompt[grounding prompt]
    prompt --> chat[ChatModel<br/>temperature 0, seed 42]
    chat --> resp[answer + sources<br/>+ latency_ms]
    embed -. local .- ollama[Ollama<br/>nomic-embed-text, qwen2.5:3b]
    chat -. local .- ollama
    embed -. CI .- offline[offline stand-ins<br/>hash embedder, extractive]
    chat -. CI .- offline
    golden[evals/golden.yaml<br/>31 questions] --> runner[evals.run]
    runner --> q
    resp --> metrics[metrics + thresholds]
    metrics --> report[JSON + HTML report<br/>exit 1 on FAIL]
    report --> pages[GitHub Pages<br/>score trend]
```

## How the eval scores an answer

| Metric | What passes | Threshold (offline / real) |
|---|---|---|
| Retrieval hit rate | One of the item's expected documents is in the top 4 chunks | >= 0.95 / >= 0.92 |
| Key fact recall | Share of the item's key facts ("$25", "3 business days") in the answer, ignoring case and thousands separators | >= 0.75 / >= 0.9 |
| Grounded answers | At least 75% of the answer's content words are in the retrieved chunks, and every number in the answer is in them | >= 0.95 / >= 0.92 |
| Refusal accuracy | Out-of-scope questions (stock tips, medical advice, a mortgage rate the docs do not cover) get the refusal sentence | >= 0.8 / >= 0.83 |
| False refusals | In-scope questions answered with the refusal sentence | <= 0.12 / <= 0.08 |
| Format checks | The response matches the `/ask` schema, the answer is not empty, it has no link that is not in the context and cites no document that was not retrieved | >= 1.0 / >= 0.96 |
| Latency p95 | 95th percentile of `latency_ms` | <= 2000 ms / <= 10000 ms |

A run with 0 items always fails. `evals/thresholds.yaml` explains each limit and its margin.

## CI

`.github/workflows/ci.yml` runs on pushes to main, pull requests and manual dispatch:

- **Unit tests:** pytest with no Ollama. The real-model test skips itself. Test counts go to the run
  summary, and the job fails if 0 tests ran.
- **Eval:** the golden set on the offline backend. The job fails when any metric is outside its
  threshold, and the scores go to the run summary.
- **Deploy (main only):** publishes the score page, with the latest offline run and the recorded
  real runs, to GitHub Pages.

To run CI on a planted branch after it is pushed:
`gh workflow run ci.yml --ref planted/bad-chunk-size`, or Actions > CI > Run workflow > pick the branch.

## Design decisions

**Scores against thresholds, not exact answers.** A correct answer can be worded many ways: two real
runs at temperature 0 gave 2 of 31 answers different wording and the same facts. An exact match on
stored answers would fail on wording and pass a wrong amount phrased like the old answer. Instead,
each answer is checked for what matters (the key facts, numbers that exist in the context, the
refusal sentence, citations of retrieved documents), and the run is gated on rates with a margin of
1-2 items.

**CI runs the eval on deterministic stand-ins, not the real models.** Pulling `qwen2.5:3b` and
`nomic-embed-text` is about 2.2 GB, and a CPU runner would make every run slow. The offline backend
uses a hashing embedder and an extractive stand-in for the chat model that answers from the
sentences in its prompt. It runs the real chunking, ChromaDB retrieval, prompt, API and metric code,
so a change to any of them moves its scores, and its scores never vary. All three planted
regressions fail it. It does not measure the real model's answer quality. That is what the local
real-model run and the recorded trend are for.

**Temperature 0 and a fixed seed do not make the output identical.** The Ollama request sets
`temperature: 0` and `seed: 42`, yet 2 of 31 answers changed wording between two runs. The likely
cause is floating-point math that is not computed in exactly the same order on every call, so a
near tie between two tokens can go either way. This is a second reason for thresholds with a margin instead of exact matches.

**Every eval question goes through `POST /ask`.** The runner builds the app in-process (or calls a
running server with `--url`) and validates each response against the response schema. A change
that breaks the API shape fails the format check, and the eval tests what a client sees.

**Grounding is a word and number check, not a second model.** An LLM judge would need another model
and would add its own variance. The check counts the answer's content words found in the retrieved
chunks (at least 75%) and requires every number in the answer to be in them. It catches invented
amounts and answers from outside knowledge. It cannot tell a correct paraphrase from a wrong one
that uses the same words; key fact recall covers part of that.

## Test inventory

From `pytest` on Python 3.12.16 (92 tests; 91 pass and 1 skips without Ollama):

| File | Tests | Covers |
|---|---:|---|
| `tests/test_chunking.py` | 14 | Word windows and overlap, document ids and titles, the corpus with default settings |
| `tests/test_store.py` | 5 | ChromaDB: closest first, k limit, re-ingest replaces chunks, empty store |
| `tests/test_prompt.py` | 5 | Context lines tagged with doc ids, grounding and refusal rules, refusal detection |
| `tests/test_ollama.py` | 9 | Request bodies (prefixes, temperature 0, seed), missing model and connection errors |
| `tests/test_service_and_api.py` | 11 | Retrieved chunks reach the prompt, `/ask` schema, 422 on bad input, 503 on model errors |
| `tests/test_cli.py` | 3 | `check` prints the pull command for missing models |
| `tests/test_metrics.py` | 24 | Each metric and the threshold gate on synthetic data |
| `tests/test_eval_run.py` | 16 | Golden set integrity, offline stand-ins, runner pass and fail exits, report escaping, score page |
| `tests/test_eval_summary.py` | 4 | Run summary markdown, exit 1 on failure, missing report or 0 items |
| `tests/test_real_ollama.py` | 1 | Real models answer a fee question from the right document (skips without Ollama) |

## What I'd add next

- More golden items, especially near misses: questions close to a document that it does not
  answer, and two-document questions.
- A small LLM-as-judge pass for answer correctness, run locally next to the word-overlap check, to
  see where they disagree.
- A real-model eval in CI on a schedule, if a runner with the models cached becomes available.
- Sentence-aware chunking. The word windows sometimes start mid-sentence, as the offline stand-in
  showed on the wire cut-off question.

## License — MIT. See LICENSE.
