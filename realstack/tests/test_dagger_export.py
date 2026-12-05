"""dagger_export: 按轮次名找 run (tag dag_<round>_NN), 不误匹配别的轮次。"""
from realstack.apps.dagger_export import find_runs


def test_find_runs_matches_round_only(tmp_path):
    for n in ("20261120_1_dag_r1_01", "20261120_2_dag_r1_02", "20261120_3_dag_r12_01", "20261120_4_dag_r1",
              "20261120_5_blend_l7"):
        (tmp_path / n).mkdir()
    (tmp_path / "20261120_6_dag_r1_03.txt").write_text("x")
    assert [p.name for p in find_runs(tmp_path, "r1")] == ["20261120_1_dag_r1_01", "20261120_2_dag_r1_02",
                                                           "20261120_4_dag_r1"]


def test_dagger_run_next_index_counts_discarded(tmp_path):
    from realstack.apps.dagger_run import next_index
    assert next_index(tmp_path, "s1") == 1
    for n in ("20261122_1_dag_s1_01", "20261122_2_dag_s1_02", "20261122_3_dag_s12_07"):
        (tmp_path / n).mkdir()
    (tmp_path / "_discarded").mkdir()
    (tmp_path / "_discarded" / "20261122_4_dag_s1_03").mkdir()
    assert next_index(tmp_path, "s1") == 4   # 丢掉的也占号
    assert next_index(tmp_path, "s12") == 8


def test_dagger_run_tags_and_discard_prompt(tmp_path, monkeypatch):
    import json
    import numpy as np
    from realstack.apps import dagger_run, run as run_mod
    seen = {}

    def fake_run(argv):
        seen["argv"] = argv
        d = tmp_path / f"20261122_150000_{argv[1]}"
        d.mkdir()
        src = np.array(["policy"] * 5 + ["teleop"] * 30 + ["policy"] * 5 + ["teleop"] * 20, dtype="U16")
        T = len(src)
        np.savez(d / "telemetry.npz", source=src, safety_mode=np.array(["RUNNING"] * T, dtype="U16"),
                 tick=np.arange(T), t=np.arange(T) / 30.0)
        (d / "events.jsonl").write_text(json.dumps({"tick": 50, "kind": "intervention",
                                                    "data": {"action": "discard_last"}}) + "\n", encoding="utf-8")
        monkeypatch.setattr(run_mod, "LAST_RUN_DIR", d)
        return "interrupted"

    assert dagger_run.main(["s1", "--runs-root", str(tmp_path)], run_fn=fake_run, ask=lambda _: "") == 0
    argv = seen["argv"]
    assert argv[:2] == ["--tag", "dag_s1_01"] and "--intervention" in argv
    assert "policy.port=9246" in argv and any(a.startswith("policy.prompt=plug the white charger") for a in argv)
    run_dir = next(tmp_path.glob("*_dag_s1_01"))
    assert dagger_run.count_segments(run_dir) == (1, 29 / 30.0, 1)   # 第二段被 z 撤销
    # 第二次: 编号 02, 选 d -> 挪到 _discarded
    assert dagger_run.main(["s1", "--runs-root", str(tmp_path)], run_fn=fake_run, ask=lambda _: "d") == 0
    assert seen["argv"][1] == "dag_s1_02"
    assert (tmp_path / "_discarded").is_dir() and not list(tmp_path.glob("*_dag_s1_02"))
