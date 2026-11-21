import json

from realstack.apps.kinematics_cli import main


def test_cli_fk_output_is_a_framed_ik_target(tmp_path, capsys):
    q = ["0"] * 7
    assert main(["fk", "--q-rad", *q]) == 0
    fk = json.loads(capsys.readouterr().out)
    target = tmp_path / "target.json"
    target.write_text(json.dumps(fk), encoding="utf-8")
    assert main(["ik", "--target", str(target), "--seed-rad", *q]) == 0
    ik = json.loads(capsys.readouterr().out)
    assert ik["success"] and ik["q_rad"] == [0.0] * 7
    assert not ik["hardware_validated"] and not ik["motion_authorized"] and not ik["path_validated"]


def test_cli_unsolved_target_returns_nonzero_and_no_joint_command(tmp_path, capsys):
    assert main(["fk", "--q-rad", *(["0"] * 7)]) == 0
    target = json.loads(capsys.readouterr().out)
    target["matrix"][0][3] = 100.0
    path = tmp_path / "unreachable.json"
    path.write_text(json.dumps(target), encoding="utf-8")
    assert main(["ik", "--target", str(path), "--seed-rad", *(["0"] * 7), "--max-evaluations", "1"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["success"] and result["q_rad"] is None


def test_cli_rejects_ambiguous_frames_and_missing_tcp(tmp_path, capsys):
    path = tmp_path / "target.json"
    path.write_text('{"matrix": []}', encoding="utf-8")
    assert main(["ik", "--target", str(path), "--seed-rad", *(["0"] * 7)]) == 2
    error = json.loads(capsys.readouterr().err)
    assert error["q_rad"] is None and not error["motion_authorized"]
    assert main(["fk", "--frame", "nero_tcp", "--q-rad", *(["0"] * 7)]) == 2
    error = json.loads(capsys.readouterr().err)
    assert error["error"]["code"] == "CALIBRATION_MISSING"
