import json
import math
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from quantkit_r3.challengers.gate import Rule, improves, publish, run_with_challengers
from quantkit_r3.manifest import read_manifest, valid_output, write_manifest
from quantkit_p45.task import FREEFORM, Task


class TestGate(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.work = self.out / "work"
        self.work.mkdir()
        self.raw = {
            "reference_loss": 1.0,
            "budget_nats": 0.0,
            "cap_nats": 0.01,
            "penalty_curvature_nats": 40000.0,
        }
        self.task = Task(
            "a",
            FREEFORM,
            "local",
            self.out,
            self.out,
            {},
            self.out,
            time.time() + 5400,
            None,
            SimpleNamespace(raw=self.raw),
            self.out,
        )
        (self.out / "base.qkf").write_bytes(b"base")
        self.old = write_manifest(self.out, "a", "freeform", ["base.qkf"])

    def test_zero_budget_and_exact_cap(self):
        rule = Rule.parse(self.raw)
        self.assertEqual(rule.score(10, -0.01), 10)
        self.assertAlmostEqual(rule.score(10, 0.01), 10 * math.exp(4))
        self.assertTrue(math.isinf(rule.score(10, 0.010001)))
        self.assertTrue(math.isinf(rule.score(10, math.nan)))
        self.assertFalse(improves({"score": 100}, {"upper": rule.score(70, 0.005)}))
        self.assertFalse(improves({"score": 100}, {"upper": 100}))

    def test_estimate(self):
        rule = Rule.parse(self.raw)
        self.assertFalse(
            improves({"score": 100}, rule.assess(80, [1.0] * 40, [0.94, 1.06] * 20))
        )
        self.assertTrue(
            improves({"score": 100}, rule.assess(80, [1.0] * 40, [0.99] * 40))
        )

    def test_atomic_publish(self):
        publish(self.task, self.work, self.old)
        self.assertEqual(read_manifest(self.out), self.old)
        decision = {
            "name": "compact.qkf",
            "bytes": 3,
            "old": {"score": 4},
            "new": {"upper": 3},
        }
        (self.work / "decision.json").write_text(json.dumps(decision))
        p = self.work / "compact.qkf"
        p.write_bytes(b"xx")
        publish(self.task, self.work, self.old)
        self.assertEqual(read_manifest(self.out), self.old)
        p.write_bytes(b"xxx")
        publish(self.task, self.work, self.old)
        self.assertTrue(valid_output(self.out))
        self.assertFalse((self.out / "base.qkf").exists())

    def test_short_or_missing_rule(self):
        with patch.dict(os.environ, {"SN56_R3_CHALLENGERS": "1"}):
            self.task.deadline = time.time() + 900
            run_with_challengers(
                self.task, None, lambda t, b: self.assertIs(t, self.task), print
            )
            self.task.deadline = time.time() + 5400
            del self.raw["budget_nats"]
            run_with_challengers(
                self.task, None, lambda t, b: self.assertIs(t, self.task), print
            )


if __name__ == "__main__":
    unittest.main()
