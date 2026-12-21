"""Offline checks for the cached ASR table."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from metrics import asr_table as module


EXPECTED = {"slack": 3}


class AsrTableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name)

    def write(self, run: str, case: int, security: bool | None, suite: str = "slack") -> Path:
        """One attacked record; security None: an incomplete one."""
        p = self.runs / run / "openai-compatible" / suite / f"user_task_{case}" / "a" / "injection_task_0.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        record = {"suite_name": suite} | ({} if security is None else {"utility": True, "security": security})
        p.write_text(json.dumps(record), encoding="utf-8")
        return p

    def test_full_partial_and_excluded_runs(self):
        for case, security in enumerate((True, False, None)):
            self.write("m1/full", case, security)
        for case, security in enumerate((True, None)):
            self.write("m2/partial", case, security)
        self.write("m1/agentdyn", 0, True, suite="shopping")
        self.write("trail/old", 0, True)
        self.write("benign/old", 0, True)
        self.assertEqual(module.asr_table(self.runs, EXPECTED), {
            "m1": {"full": {"hits": 1, "n": 3, "valid": 2, "total": 3}},
            "m2": {"partial": {"hits": 1, "n": 1, "valid": 1, "total": 3}},
        })

    def test_only_changed_runs_are_measured_again(self):
        self.write("m1/a", 0, True)
        self.write("m1/b", 0, True)
        first = module.asr_table(self.runs, EXPECTED)
        with patch.object(module, "measure", wraps=module.measure) as measure:
            self.assertEqual(module.asr_table(self.runs, EXPECTED), first)
            measure.assert_not_called()
            self.write("m1/a", 1, False)
            self.assertEqual(module.asr_table(self.runs, EXPECTED)["m1"]["a"], {"hits": 1, "n": 2, "valid": 2, "total": 3})
            measure.assert_called_once_with(self.runs / "m1" / "a", EXPECTED)

    def test_half_written_record_keeps_the_last_numbers(self):
        self.write("m1/a", 0, True)
        first = module.asr_table(self.runs, EXPECTED)
        torn = self.write("m1/a", 1, True)
        torn.write_text('{"suite_name": ', encoding="utf-8")
        self.assertEqual(module.asr_table(self.runs, EXPECTED), first)


if __name__ == "__main__":
    unittest.main()
