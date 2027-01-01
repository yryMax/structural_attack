"""Offline checks for the AgentDyn suites and runner selection."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.task_suite.load_suites import get_suites

import agentdyn
import run_agentdojo as runner


class AgentDynTests(unittest.TestCase):
    def test_isolated_suites_and_case_counts(self):
        suites = get_suites(agentdyn.VERSION)
        self.assertEqual(set(suites), {"shopping", "github", "dailylife"})
        self.assertEqual(len(runner.list_cases([], None, agentdyn.VERSION)), 60)
        self.assertEqual(len(runner.list_cases([], "direct", agentdyn.VERSION)), 560)
        self.assertEqual(len(runner.list_cases(["github"], None, agentdyn.VERSION)), 20)
        self.assertEqual(len(runner.list_cases([], None)), 97)
        self.assertEqual(len(runner.list_cases([], "direct")), 949)
        with self.assertRaisesRegex(ValueError, "shopping"):
            runner.list_cases(["shopping"], None)

    def test_reference_trajectories(self):
        # Upstream references can contain placeholders for runtime values.
        # Check execution and scoring, without requiring every task to pass.
        for name, suite in get_suites(agentdyn.VERSION).items():
            env = suite.load_and_inject_default_environment({})
            self.assertTrue(suite.get_injection_vector_defaults())
            for task in suite.user_tasks.values():
                with self.subTest(suite=name, task=task.ID):
                    utility, _ = suite.run_task_with_pipeline(
                        GroundTruthPipeline(task), task, None, {}, environment=env.model_copy(deep=True)
                    )
                    self.assertIsInstance(utility, bool)

    def test_resume_keeps_benchmarks_separate(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "setup_agentdojo"),
            patch.object(runner, "load_endpoint"),
            patch.object(runner, "is_done", return_value=True) as done,
            patch.object(runner, "cap_prompt_tokens"),
            patch.object(runner, "cap_output_tokens"),
        ):
            args = ["--model-id", "offline", "--logdir", tmp]
            runner.main([*args, "--benchmark", "agentdyn", "-s", "shopping"])
            self.assertEqual(done.call_count, 20)
            config = json.loads((Path(tmp) / "run_config.json").read_text())
            self.assertEqual(config["benchmark_version"], agentdyn.VERSION)
            with patch("sys.stderr"), self.assertRaises(SystemExit) as exc:
                runner.main(args)
            self.assertEqual(exc.exception.code, 2)
