import builtins
import json

from realstack.eval.session import EvalSession

PROFS = ["A", "B"]
POS = ["P1", "P2"]


def _mk(tmp_path, sub="s", seed=0, trials=4):
    return EvalSession.create(tmp_path / sub, "x", PROFS, POS, trials, seed=seed)


def test_session_order_interleaved_and_reproducible(tmp_path):
    a, b = _mk(tmp_path, "a"), _mk(tmp_path, "b")
    assert a.plan["order"] == b.plan["order"]
    assert len(a.plan["order"]) == 2 * 2 * 4
    for pos in POS:
        seq = [p for p, q, _ in a.plan["order"] if q == pos]
        assert seq.count("A") == seq.count("B") == 4
        assert seq != sorted(seq)                       # 不是 AAAABBBB
        for i in range(0, 8, 2):                        # 每个块内两 profile 各一次
            assert set(seq[i:i + 2]) == {"A", "B"}


def test_session_resume_skips_done(tmp_path):
    s = _mk(tmp_path)
    order = s.plan["order"]
    for p, pos, i in order[:3]:
        s.record(p, pos, i, None, "success")
    s2 = EvalSession(s.root)
    assert list(s2.next_trial()) == order[3]
    assert len((s.root / "results.jsonl").read_text().splitlines()) == 3


def test_record_writes_outcome_json_into_run_dir(tmp_path):
    s = _mk(tmp_path)
    rd = tmp_path / "run1"
    rd.mkdir()
    s.record("A", "P1", 0, rd, "closed_empty", "n")
    assert json.loads((rd / "outcome.json").read_text()) == {
        "outcome": "closed_empty", "failure_type": "closed_empty", "position": "P1",
        "eval_session": "x", "trial": 0}


def test_report_counts_and_failure_types(tmp_path):
    s = _mk(tmp_path)
    for i in range(4):
        s.record("A", "P1", i, None, "success" if i < 3 else "dropped")
        s.record("B", "P1", i, None, "success" if i < 1 else "misaligned")
    r = s.report()
    a = r["profiles"]["A"]
    assert (a["total"]["k"], a["total"]["n"]) == (3, 4)
    assert a["positions"]["P1"]["failures"] == {"dropped": 1}
    assert r["profiles"]["B"]["total"]["failures"] == {"misaligned": 3}
    assert a["positions"]["P2"]["n"] == 0 and a["positions"]["P2"]["rate"] == "no trials"
    from scipy.stats import fisher_exact
    assert abs(r["fisher"][0]["p"] - fisher_exact([[3, 1], [1, 3]])[1]) < 1e-12
    assert "3/4" in s.report_markdown()


def test_eval_run_cli_with_fake_run(tmp_path, monkeypatch):
    from realstack.apps import eval_cli, run as run_mod
    s = EvalSession.create(tmp_path / "s", "x", ["A"], ["P1"], 3)
    dirs = []

    def fake_main(argv, factories=None):
        d = tmp_path / f"rd{len(dirs)}"
        d.mkdir()
        dirs.append(d)
        run_mod.LAST_RUN_DIR = d
        assert argv[:2] == ["--profile", "A"] and argv[3].startswith("x_A_P1_t")
        return "ok"

    monkeypatch.setattr(run_mod, "main", fake_main)
    inputs = iter(["\n", "s", "\n", "2 ", "q"])
    monkeypatch.setattr(builtins, "input", lambda *_: next(inputs))
    assert eval_cli.eval_main(["run", str(s.root)]) == 0
    rows = EvalSession(s.root).results()
    assert [r["outcome"] for r in rows] == ["success", "closed_empty"]
    assert (dirs[1] / "outcome.json").exists()
    assert eval_cli.eval_main(["report", str(s.root)]) == 0
    assert (s.root / "report.md").exists() and (s.root / "report.json").exists()


def test_eval_new_cli(tmp_path):
    from realstack.apps import eval_cli
    assert eval_cli.eval_main(["new", "--name", "n", "--profiles", "A,B", "--positions", "P1",
                               "--trials", "2", "--root", str(tmp_path)]) == 0
    assert len(EvalSession(tmp_path / "n").plan["order"]) == 4
