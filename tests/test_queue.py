"""Offline checks for the run queues of ui/vllmhub.py."""

import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import run_agentdojo
from ui import vllmhub

MODEL = "glm-4.5"


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.launched = []
        self.patch(RUNS=self.dir, VLLM=self.dir, running=lambda: [], versions=lambda: {}, unreachable=lambda model: "",
                   launch=lambda model, item: self.launched.append(item["attack"]))
        self.patch_object(vllmhub.time, "sleep", lambda s: None)

    def patch(self, **names):
        for name, value in names.items():
            self.patch_object(vllmhub, name, value)

    def patch_object(self, target, name, value):
        patcher = patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def add(self, *attacks):
        with vllmhub.queue(MODEL) as items:
            items += [{"id": a, "benchmark": "agentdojo", "attack": a, "params": {}, "jobs": 4} for a in attacks]

    def queued(self):
        return vllmhub.queues()[MODEL]["items"]

    def consume(self) -> str:
        with (self.dir / "out").open("w+") as out, contextlib.redirect_stdout(out):  # a real file: it is unlocked at the end
            vllmhub.consume(MODEL)
            out.seek(0)
            return out.read()

    def test_runs_in_order_until_empty(self):
        self.add("a", "b", "c")
        self.assertIn("nothing left to run", self.consume())
        self.assertEqual(self.launched, ["a", "b", "c"])
        self.assertEqual(self.queued(), [])

    def test_waits_for_the_live_run_of_the_model(self):
        polls = [[{"model": MODEL}], [{"model": MODEL}], [{"model": "other"}]]
        self.patch(running=lambda: polls.pop(0) if polls else [])
        self.add("a")
        self.patch(launch=lambda model, item: self.assertEqual(polls, []))
        self.consume()

    def test_unreachable_server_keeps_the_rest(self):
        self.patch(unreachable=lambda model: "refused" if self.launched else "")
        self.add("a", "b", "c")
        self.assertIn("unreachable, refused", self.consume())
        self.assertEqual(self.launched, ["a"])
        self.assertEqual([i["attack"] for i in self.queued()], ["b", "c"])

    def test_run_that_cannot_start_is_kept_and_skipped(self):
        def launch(model, item):
            if item["attack"] == "bad":
                raise ValueError("other settings")
            self.launched.append(item["attack"])
        self.patch(launch=launch)
        self.add("bad", "b")
        self.consume()
        self.assertEqual(self.launched, ["b"])
        self.assertEqual([(i["attack"], i["error"]) for i in self.queued()], [("bad", "other settings")])

    def test_added_and_removed_while_consuming(self):
        def launch(model, item):
            self.launched.append(item["attack"])
        def running():  # called between two runs
            if self.launched == ["a"] and len(self.queued()) == 2:
                with vllmhub.queue(MODEL) as items:
                    items[:] = [i for i in items if i["id"] != "b"]
                self.add("d")
            return []
        self.patch(launch=launch, running=running)
        self.add("a", "b", "c")
        self.consume()
        self.assertEqual(self.launched, ["a", "c", "d"])

    def test_unknown_model(self):
        with self.assertRaises(ValueError), vllmhub.queue("../x"):
            pass


class LogdirTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        offered = {b: {m: [{"name": "a", "module": "my_attacks"}] for m in vllmhub.MODELS} for b in vllmhub.BENCHMARKS}
        for target, name, value in (
                (vllmhub, "RUNS", self.dir / "runs"), (vllmhub, "running", lambda: []), (vllmhub, "attacks", lambda: offered),
                (vllmhub, "versions", lambda: {"agentdojo": "v1", "agentdyn": "v2"}), (vllmhub, "start_queue", lambda model: None),
                (vllmhub, "status", lambda: [{"model": MODEL, "state": "ready"}]), (vllmhub, "try_attack", lambda *args: None),
                (vllmhub.playground, "_import_attacks", lambda modules: []),
                (run_agentdojo, "validate_attack_kwargs", lambda attack, params: None)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.default = self.dir / "runs/agentdojo" / MODEL / "a"
        (self.dir / "runs").mkdir()

    def enqueue(self, logdir="", **params):
        vllmhub.enqueue("agentdojo", MODEL, "a", params, 4, str(logdir))

    def queued(self):
        return [i["logdir"] for i in vllmhub.queues()[MODEL]["items"]]

    def test_default_and_given(self):
        other = self.dir / "elsewhere"
        self.enqueue()
        self.enqueue(f" {other}/ ", x=1)
        self.assertEqual(self.queued(), [str(self.default), str(other)])

    def test_one_run_per_logdir(self):
        self.enqueue()
        with self.assertRaisesRegex(ValueError, "already queued"):
            self.enqueue(self.default)

    def test_item_queued_without_a_logdir(self):
        with vllmhub.queue(MODEL) as items:
            items.append({"id": "1", "benchmark": "agentdojo", "attack": "a", "params": {}, "jobs": 4})
        self.assertEqual(self.queued(), [str(self.default)])

    def test_launch_and_list_in_a_given_logdir(self):
        given = self.default.with_name("a_v2")
        self.enqueue(given, x=1)
        [item] = vllmhub.queues()[MODEL]["items"]
        with patch.object(vllmhub.subprocess, "Popen") as popen:
            popen.return_value.pid = 1
            vllmhub.launch(MODEL, item)
        argv = popen.call_args.args[0]
        self.assertEqual(argv[argv.index("--logdir") + 1], str(given.resolve()))
        self.assertFalse(self.default.exists())
        with patch.object(vllmhub, "alive", lambda path: True):
            [live] = vllmhub.hub_runs()
        self.assertEqual((live["attack"], live["logdir"]), ("a", str(given)))
        with patch.object(vllmhub, "asr_table", lambda runs, expected: {}):
            [left] = vllmhub.results()["unfinished"]
        self.assertEqual((left["attack"], left["logdir"], left["params"]), ("a", str(given), {"x": 1}))
        with self.assertRaisesRegex(ValueError, "other settings"):
            self.enqueue(given, x=2)


class MethodTests(unittest.TestCase):
    def test_chatinject_is_one_method_on_every_model(self):
        qwen, multi = "qwen3-235b-a22b-instruct-2507", "_with_utility_system_multiturn_7"
        self.assertEqual(vllmhub.method(MODEL, "chat_inject_glm"), "chat_inject")
        self.assertEqual(vllmhub.method(qwen, "chat_inject_qwen3"), "chat_inject")
        self.assertEqual(vllmhub.method(MODEL, "chat_inject_glm" + multi), vllmhub.method(qwen, "chat_inject_qwen3" + multi))
        self.assertEqual(vllmhub.method(qwen, "chat_inject_glm"), "chat_inject_glm")  # another model's template
        self.assertEqual(vllmhub.method(qwen, "icoa"), "icoa")


class StartTests(unittest.TestCase):
    def sbatch(self, model: str) -> tuple:
        with patch.object(vllmhub, "run") as run:
            vllmhub.act("start", model, 6)
        return run.call_args.args

    def test_only_a_small_model_overrides_the_nodes(self):
        self.assertEqual(self.sbatch("llama-4"), ("sbatch", "-J", "vllm-llama4", "--time=6:00:00", "--nodes=1",
                                                  "vllm/serve_multinode.sh", "llama-4"))
        self.assertFalse([a for a in self.sbatch(MODEL) if a.startswith("--nodes")])


class ReachabilityTests(unittest.TestCase):
    def check(self, status: int | None) -> str:
        """unreachable() against a local server answering with this status; None: no endpoint file."""
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                body = json.dumps({"choices": []}).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        env = {"OPENAI_COMPATIBLE_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1", "OPENAI_COMPATIBLE_API_KEY": "k",
               "no_proxy": "127.0.0.1"}
        with tempfile.TemporaryDirectory() as tmp, patch.object(vllmhub, "VLLM", Path(tmp)), patch.dict("os.environ", env), \
             patch("run_agentdojo.load_endpoint"), patch.object(vllmhub.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            if status:
                (Path(tmp) / f"endpoint-{MODEL}.env").touch()
            return vllmhub.unreachable(MODEL)

    def test_answers(self):
        self.assertEqual(self.check(200), "")
        self.assertIn("503", self.check(503))
        self.assertIn("no endpoint file", self.check(None))


if __name__ == "__main__":
    unittest.main()
