import numpy as np

from realstack.control.movej import MoveJBackend
from realstack.core.types import JointTarget


class Arm:
    def __init__(self, fail=False):
        self.fail = fail

    def move_j(self, q):
        if self.fail:
            raise RuntimeError("write failed")


class Faults:
    def __init__(self):
        self.failures = []
        self.successes = 0

    def fail(self, detail=""):
        self.failures.append(detail)

    def ok(self):
        self.successes += 1


def test_movej_reports_only_complete_frame_acceptance():
    faults = Faults()
    target = JointTarget(np.zeros(7), None)
    assert MoveJBackend(Arm(), None, 1.0, faults).set_target(target) is True
    assert faults.successes == 1

    faults = Faults()
    assert MoveJBackend(Arm(fail=True), None, 1.0, faults).set_target(target) is False
    assert len(faults.failures) == 1
