import json

from evals import summary
from tests.test_eval_run import sample_report


def write(tmp_path, report):
    path = tmp_path / "eval-offline.json"
    path.write_text(json.dumps(report))
    return path


def test_passing_report_writes_a_markdown_table_to_the_step_summary(tmp_path, monkeypatch):
    target = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(target))

    assert summary.main([str(write(tmp_path, sample_report()))]) == 0

    text = target.read_text()
    assert text.startswith("## Eval (offline): PASS")
    assert "| Items evaluated | 1 | >= 1 | PASS |" in text
    assert "Items that failed (0): none" in text


def test_failed_threshold_exits_1_and_lists_failed_items(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    report = sample_report()
    report["passed"] = False
    report["items"][0]["passed"] = False

    assert summary.main([str(write(tmp_path, report))]) == 1


def test_missing_report_exits_1(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    assert summary.main([str(tmp_path / "nope.json")]) == 1
    assert "the eval did not run" in capsys.readouterr().out


def test_report_with_0_items_exits_1_even_if_marked_passed(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    report = sample_report()
    report["summary"]["items"] = 0

    assert summary.main([str(write(tmp_path, report))]) == 1
