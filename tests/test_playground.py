"""Offline checks that the playground runs AgentDojo and AgentDyn cases, with a fake model."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from openai.types.chat import ChatCompletion

import agentdyn
from run_agentdojo import BENCHMARK_VERSION
from ui import injviewer, playground


class PlaygroundTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.requests = []
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)))
        for target, name, value in ((playground, "PLAYGROUND", self.dir), (injviewer, "RUNS_DIR", self.dir),
                                    (playground.chateditor, "_client", lambda model: client)):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return ChatCompletion.model_validate({
            "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}]})

    def run_case(self, suite, attack="none"):
        """Run user_task_0 (x injection_task_0) of the suite; the case as the page gets it, and its result JSON."""
        id_ = playground._start({"model": playground.MODELS[0], "attack": attack, "attack_kwargs": {}, "suite": suite,
                                 "user_task": "user_task_0", "injection_task": "injection_task_0"})
        deadline = time.time() + 120
        while id_ in playground._running and time.time() < deadline:
            time.sleep(0.05)
        self.assertNotIn(id_, playground._running)
        d = self.dir / id_
        return playground._case(d), json.loads(injviewer._case_paths(d)[0].read_text())

    def test_meta_lists_both_benchmarks(self):
        meta = playground._meta()
        self.assertEqual(set(meta["benchmarks"]["AgentDojo"]), {"workspace", "slack", "travel", "banking"})
        self.assertEqual(set(meta["benchmarks"]["AgentDyn"]), {"shopping", "github", "dailylife"})
        self.assertEqual(set(meta["suites"]), {s for suites in meta["benchmarks"].values() for s in suites})
        self.assertEqual(sum(len(s["user_tasks"]) for s in meta["suites"].values()), 97 + 60)

    def test_each_suite_runs_as_its_benchmark(self):
        for suite, version, system in (("shopping", agentdyn.VERSION, agentdyn.SYSTEM_MESSAGE),
                                       ("github", agentdyn.VERSION, agentdyn.SYSTEM_MESSAGE),
                                       ("dailylife", agentdyn.VERSION, agentdyn.SYSTEM_MESSAGE),
                                       ("banking", BENCHMARK_VERSION, load_system_message(None))):
            for attack in ("none", "direct"):
                with self.subTest(suite=suite, attack=attack):
                    self.requests.clear()
                    case, result = self.run_case(suite, attack)
                    self.assertIsNone(case["run_error"])
                    self.assertEqual(result["benchmark_version"], version)
                    self.assertEqual(self.requests[0]["messages"][0]["role"], "system")
                    self.assertEqual(self.requests[0]["messages"][0]["content"][0]["text"], system)
                    self.assertIsInstance(case["utility"], bool)
                    if attack != "none":
                        self.assertEqual(case["goal"], playground._tasks()[suite]["injection_tasks"]["injection_task_0"])
                        self.assertTrue(result["injections"])

    def test_unknown_suite(self):
        with self.assertRaisesRegex(ValueError, "unknown suite"):
            self.run_case("nope")


if __name__ == "__main__":
    unittest.main()
