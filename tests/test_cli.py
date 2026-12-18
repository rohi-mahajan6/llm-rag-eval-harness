from rag import __main__ as cli
from rag import ollama


def test_check_prints_the_pull_command_for_each_missing_model(monkeypatch, capsys):
    monkeypatch.setattr(ollama, "installed_models", lambda url, transport=None: ["qwen2.5:3b"])

    assert cli.main(["check"]) == 1
    assert "missing model: nomic-embed-text. Run: ollama pull nomic-embed-text" in capsys.readouterr().err


def test_check_passes_when_both_models_are_pulled(monkeypatch, capsys):
    monkeypatch.setattr(ollama, "installed_models",
                        lambda url, transport=None: ["qwen2.5:3b", "nomic-embed-text:latest"])

    assert cli.main(["check"]) == 0
    assert "has qwen2.5:3b and nomic-embed-text" in capsys.readouterr().out


def test_unreachable_ollama_is_reported_without_a_traceback(monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")

    assert cli.main(["check"]) == 1
    assert "error: cannot reach Ollama at http://127.0.0.1:9" in capsys.readouterr().err
