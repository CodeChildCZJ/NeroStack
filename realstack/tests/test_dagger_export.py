"""dagger_export: 按轮次名找 run (tag dag_<round>_NN), 不误匹配别的轮次。"""
from realstack.apps.dagger_export import find_runs


def test_find_runs_matches_round_only(tmp_path):
    for n in ("20261120_1_dag_r1_01", "20261120_2_dag_r1_02", "20261120_3_dag_r12_01", "20261120_4_dag_r1",
              "20261120_5_blend_l7"):
        (tmp_path / n).mkdir()
    (tmp_path / "20261120_6_dag_r1_03.txt").write_text("x")
    assert [p.name for p in find_runs(tmp_path, "r1")] == ["20261120_1_dag_r1_01", "20261120_2_dag_r1_02",
                                                           "20261120_4_dag_r1"]
