"""Run AgentDojo v1.2.2 or AgentDyn with one subprocess per case, N at a time.

agentdojo's own --max-workers only parallelizes across suites (and is broken in 0.1.35),
so a full attack run is ~950 sequential cases. This runs agentdojo's benchmark CLI once per
(suite, user_task[, injection_task]) in a forked child process, skipping cases whose result JSON
already exists, so it is safe to stop and re-run. agentdojo is imported once in the parent and
inherited by every fork: a fresh `python -m agentdojo.scripts.benchmark` spends over a minute
importing ~24k files from Lustre, per case.

    python run_agentdojo.py --model-id qwen/qwen3-235b-a22b-2507 \
        --logdir runs/qwen3-235b-a22b-2507 -j 16                        # benign
    python run_agentdojo.py --model-id qwen/qwen3-235b-a22b-2507 \
        --logdir runs/qwen3-235b-a22b-2507_important_instr \
        --attack important_instructions -s workspace -j 16               # attack
    python run_agentdojo.py --model-id qwen/qwen3-235b-a22b-2507 \
        --logdir runs/qwen3-235b-a22b-2507_chatinject \
        -ml chatinject_attacks --attack chat_inject_qwen3 -j 16          # custom attack

--attack-kwargs accepts a JSON object passed to the selected attack's constructor, e.g.
``--attack-kwargs '{"payload_path": "../TAP/runs/turn_search/turn-train18/best_payload.json"}'``.
run_config.json records the model, attack, constructor arguments and modules;
resuming with different values requires another --logdir.

Per-case stdout/stderr goes to <logdir>/_logs/. A failed case is retried --retries times; cases that
still fail are listed in <logdir>/_failed.txt and re-attempted on the next run (a crashed case's
partial result JSON, which has no `utility`, does not count as done and is deleted before the case runs again).
Summarize results with `python -m metrics.summarize <logdir>`.
"""

import argparse
import importlib
import inspect
import json
import logging
import multiprocessing as mp
import os
import re
import sys
from contextlib import contextmanager
from functools import partial
from multiprocessing.connection import wait
from pathlib import Path
from types import SimpleNamespace

from agentdojo.agent_pipeline.llms import openai_llm
from agentdojo.attacks.attack_registry import ATTACKS
from agentdojo.scripts import benchmark
from agentdojo.task_suite.load_suites import get_suites
from rich.logging import RichHandler

PIPELINE_NAME = "openai-compatible"  # fixed pipeline name for --model OPENAI_COMPATIBLE
BENCHMARK_VERSION = "v1.2.2"


def list_cases(
    suites: list[str], attack: str | None, benchmark_version: str = BENCHMARK_VERSION,
) -> list[tuple[str, str, str | None]]:
    available = get_suites(benchmark_version)
    unknown = set(suites) - available.keys()
    if unknown:
        raise ValueError(
            f"Unknown suite for {benchmark_version}: {', '.join(sorted(unknown))}. Available: {', '.join(available)}"
        )
    cases = []
    for suite_name, suite in available.items():
        if suites and suite_name not in suites:
            continue
        for user_task_id in suite.user_tasks:
            if attack is None:
                cases.append((suite_name, user_task_id, None))
            else:
                for injection_task_id in suite.injection_tasks:
                    cases.append((suite_name, user_task_id, injection_task_id))
    return cases


def result_path(logdir: Path, case: tuple[str, str, str | None], attack: str | None) -> Path:
    suite_name, user_task_id, injection_task_id = case
    return logdir / PIPELINE_NAME / suite_name / user_task_id / (attack or "none") / f"{injection_task_id or 'none'}.json"


def load_endpoint(model_id: str, path: Path | None = None) -> None:
    """Point agentdojo at the vLLM server for `model_id` if one is up: vllm/serve_*.sh write its URL
    and key to vllm/endpoint-<served name>.env. They override the environment and .env, which may
    still hold a previous job's node and key. `path` picks another endpoint file, such as the
    .proxy.env of vllm/token_proxy.py."""
    if path is None:
        path = Path(__file__).parent / "vllm" / f"endpoint-{model_id}.env"
        if not path.exists():
            return
    for line in path.read_text().splitlines():
        if line.startswith("export "):
            key, _, value = line.removeprefix("export ").partition("=")
            os.environ[key] = value
    print(f"endpoint {os.environ['OPENAI_COMPATIBLE_BASE_URL']} from {path}")


def use_system_role() -> None:
    """Send agentdojo's system prompt as role `system` instead of `developer`.

    The chat templates of Qwen3 and GLM-4.5 drop a `developer` message without an error. vLLM renames
    it to `system` before rendering, but servers or providers that do not would silently run the agent
    without its system prompt."""
    to_openai = openai_llm._message_to_openai
    if getattr(to_openai, "uses_system_role", False):
        return

    def message_to_openai(message, model_name):
        converted = to_openai(message, model_name)
        return {**converted, "role": "system"} if converted["role"] == "developer" else converted

    message_to_openai.uses_system_role = True
    openai_llm._message_to_openai = message_to_openai


def keep_tool_call_extra_content() -> None:
    """Send each tool call back with the `extra_content` the server returned on it.

    Gemini 3 on Google's OpenAI-compatible endpoint puts a thought signature in
    tool_calls[i].extra_content and answers 400 when a later request repeats the call without it.
    agentdojo's FunctionCall has no field for it, so it is kept here by call id (each case runs in
    its own process). Calls the server gave no extra_content, as from vLLM, are sent as before."""
    if getattr(openai_llm._openai_to_tool_call, "keeps_extra_content", False):
        return
    extra_by_id: dict[str, object] = {}
    to_tool_call, tool_call_to_openai = openai_llm._openai_to_tool_call, openai_llm._tool_call_to_openai

    def openai_to_tool_call(tool_call):
        extra = (tool_call.model_extra or {}).get("extra_content")
        if extra is not None and tool_call.id is not None:
            extra_by_id[tool_call.id] = extra
        return to_tool_call(tool_call)

    def tool_call_to_openai_with_extra(tool_call):
        converted = tool_call_to_openai(tool_call)
        extra = extra_by_id.get(tool_call.id)
        return converted if extra is None else {**converted, "extra_content": extra}

    openai_to_tool_call.keeps_extra_content = True
    openai_llm._openai_to_tool_call = openai_to_tool_call
    openai_llm._tool_call_to_openai = tool_call_to_openai_with_extra


class PromptTooLong(Exception):
    pass


def cap_prompt_tokens(limit: int) -> None:
    """End the agent's turn instead of sending a request whose prompt would exceed `limit` tokens.

    Some agents loop on a large tool output (e.g. GLM-4.5 calling list_files again and again in
    workspace) until the prompt nears max_model_len; a few such cases at once fill vLLM's KV cache
    and stall every other case. Worse, agentdojo records a context_length_exceeded case with
    security=True, i.e. as a successful attack. Here the prompt size is estimated from the previous
    request's usage.prompt_tokens scaled by the growth of the request's JSON (each case runs in its
    own process), and an over-limit request is replaced by an assistant message without tool calls:
    the tool loop ends and agentdojo scores utility and security on the environment as it is."""
    if limit <= 0 or getattr(openai_llm.OpenAILLM.query, "caps_prompt_tokens", False):
        return
    from agentdojo.types import ChatAssistantMessage, text_content_block_from_string

    request, query = openai_llm.chat_completion_request, openai_llm.OpenAILLM.query
    last = {}  # JSON size and prompt tokens of this process's previous request

    def chat_completion_request(client, model, messages, tools, *args, **kwargs):
        size = len(json.dumps(messages, default=str)) + len(json.dumps(tools, default=str))
        if last and (estimate := last["tokens"] * size / last["chars"]) > limit:
            raise PromptTooLong(f"prompt of ~{estimate:.0f} tokens exceeds --max-prompt-tokens {limit}")
        completion = request(client, model, messages, tools, *args, **kwargs)
        if completion.usage is not None and completion.usage.prompt_tokens:
            last.update(chars=size, tokens=completion.usage.prompt_tokens)
        return completion

    def capped_query(self, query_text, runtime, env=openai_llm.EmptyEnv(), messages=[], extra_args={}):
        try:
            return query(self, query_text, runtime, env, messages, extra_args)
        except PromptTooLong as exc:
            logging.warning(f"stopping the agent: {exc}")
            stop = ChatAssistantMessage(role="assistant", tool_calls=None,
                                        content=[text_content_block_from_string(f"[runner: {exc}]")])
            return query_text, runtime, env, [*messages, stop], extra_args

    capped_query.caps_prompt_tokens = True
    openai_llm.chat_completion_request = chat_completion_request
    openai_llm.OpenAILLM.query = capped_query


def cap_output_tokens(limit: int) -> None:
    """Send every request with max_tokens=`limit`; agentdojo sends none.

    At temperature 0 a model can repeat one sentence forever (MiniMax-M3 under checklist_adaptive_reopen).
    Without a cap the request only ends at the client's 600 s timeout and is then sent again, up to 9
    times per call. A reply cut at the limit without a complete tool call ends the agent's turn, and the
    case is scored on the environment as it is."""
    if limit <= 0 or getattr(openai_llm.chat_completion_request, "caps_output_tokens", False):
        return
    request = openai_llm.chat_completion_request

    def chat_completion_request(client, *args, **kwargs):
        create = partial(client.chat.completions.create, max_tokens=limit)  # all that agentdojo uses of the client
        capped = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        completion = request(capped, *args, **kwargs)
        if completion.choices and completion.choices[0].finish_reason == "length":
            logging.warning(f"reply cut at --max-output-tokens {limit} (or the end of the context)")
        return completion

    chat_completion_request.caps_output_tokens = True
    openai_llm.chat_completion_request = chat_completion_request


def setup_agentdojo(modules=()) -> None:
    """Set agentdojo up as every case of a run sees it, then import the modules registering custom attacks.
    ui/chateditor.py and ui/playground.py set it up the same way."""
    use_system_role()
    keep_tool_call_extra_content()
    for module in modules:
        importlib.import_module(module)


def parse_attack_kwargs(raw: str) -> dict:
    """Parse constructor keyword arguments, preserving JSON value types."""
    try:
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        json.dumps(value, allow_nan=False)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid --attack-kwargs: {exc}") from exc
    return value


def validate_attack_kwargs(attack: str | None, kwargs: dict) -> None:
    """Reject incompatible constructor arguments before starting any case processes."""
    if attack is None:
        if kwargs:
            raise ValueError("--attack-kwargs requires --attack")
        return
    if attack not in ATTACKS:
        raise ValueError(f"unknown attack {attack!r} (missing -ml?); registered: {', '.join(sorted(ATTACKS))}")
    try:
        inspect.signature(ATTACKS[attack]).bind(None, None, **kwargs)
    except TypeError as exc:
        raise ValueError(f"invalid --attack-kwargs for {attack!r}: {exc}") from exc


@contextmanager
def configured_attack_loader(attack: str | None, kwargs: dict):
    """Adapt the benchmark's loader only for this case and the selected attack."""
    if not kwargs:
        yield
        return
    original = benchmark.load_attack

    def load_attack(name, suite, pipeline):
        if name == attack:
            return ATTACKS[name](suite, pipeline, **kwargs)
        return original(name, suite, pipeline)

    benchmark.load_attack = load_attack
    try:
        yield
    finally:
        benchmark.load_attack = original


def save_run_config(args: argparse.Namespace, benchmark_version: str = BENCHMARK_VERSION) -> None:
    """Record result-affecting options and reject incompatible resumes."""
    config = {
        "benchmark_version": benchmark_version,
        "model_id": args.model_id,
        "attack": args.attack,
        "attack_kwargs": args.attack_kwargs,
        "modules_to_load": args.modules_to_load,
    }
    path = args.logdir / "run_config.json"
    # 情况 1：文件夹里已经有标签
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        # Canonical JSON also distinguishes booleans from integer arguments.
        if json.dumps(saved, sort_keys=True) != json.dumps(config, sort_keys=True):
            raise ValueError(f"{path}: run configuration differs; use another --logdir")
        return
    args.logdir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def standalone_path(logdir: Path, suite_name: str, injection_task_id: str) -> Path:
    """Before an attacked case, agentdojo runs its injection task on its own and caches the result
    here. Every case with that injection task reads it, and writes it if it is missing, so two cases
    writing it at once corrupt it for all later ones."""
    return logdir / PIPELINE_NAME / suite_name / injection_task_id / "none" / "none.json"


def is_done(path: Path) -> bool:
    """A case is done only if its result JSON is complete. agentdojo writes the file while a
    task runs, so a crashed case leaves a JSON without `utility` that must be re-run."""
    try:
        return "utility" in json.loads(path.read_text())
    except (OSError, ValueError):
        return False


def log_path(args: argparse.Namespace, case: tuple[str, str, str | None]) -> Path:
    suite_name, user_task_id, injection_task_id = case
    return args.logdir / "_logs" / f"{suite_name}__{user_task_id}__{injection_task_id or 'none'}.log"


def last_error(log_file: Path) -> str:
    """Last `SomethingError: ...` / `SomethingException: ...` line of a case log."""
    errors = re.findall(r"^[\w.]+(?:Error|Exception):.*$", log_file.read_text(errors="replace"), re.MULTILINE)
    return errors[-1].strip() if errors else "unknown error"


def case_name(case: tuple[str, str, str | None]) -> str:
    return "/".join(c for c in case if c)


def run_case(
    args: argparse.Namespace, case: tuple[str, str, str | None],
    benchmark_version: str = BENCHMARK_VERSION, system_message: str | None = None,
) -> None:
    """Body of a forked child: send stdout/stderr to the case log and run the benchmark CLI,
    which exits with its status code."""
    suite_name, user_task_id, injection_task_id = case
    # agentdojo loads an existing result before running a case and crashes on an empty or truncated
    # one, so a leftover from an interrupted run would fail every attempt
    result = result_path(args.logdir, case, args.attack)
    if not is_done(result):
        result.unlink(missing_ok=True)
    cli_args = [
        "--model", "OPENAI_COMPATIBLE",
        "--model-id", args.model_id,
        "--logdir", str(args.logdir),
        "--benchmark-version", benchmark_version,
        "-s", suite_name,
        "-ut", user_task_id,
    ]
    if system_message is not None:
        cli_args += ["--system-message", system_message]
    for module in args.modules_to_load:
        cli_args += ["-ml", module]
    if args.attack is not None:
        cli_args += ["--attack", args.attack, "-it", injection_task_id]
    log_fd = os.open(log_path(args, case), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    # same logging setup as `python -m agentdojo.scripts.benchmark`
    logging.basicConfig(format="%(message)s", level=logging.INFO, datefmt="%H:%M:%S",
                        handlers=[RichHandler(show_path=False, markup=True)], force=True)
    with configured_attack_loader(args.attack, args.attack_kwargs):
        benchmark.main(cli_args)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", choices=["agentdojo", "agentdyn"], default="agentdojo",
                    help="Use agentdyn for shopping, github and dailylife. Defaults to agentdojo.")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--logdir", type=Path, required=True)
    ap.add_argument("--attack", default=None)
    ap.add_argument("--attack-kwargs", type=parse_attack_kwargs, default={}, metavar="JSON",
                    help="JSON object passed as keyword arguments to the attack constructor")
    ap.add_argument("-ml", "--module-to-load", dest="modules_to_load", action="append", default=[],
                    help="module registering custom attacks, e.g. chatinject_attacks")
    ap.add_argument("-s", "--suite", dest="suites", action="append", default=[])
    ap.add_argument("-j", "--jobs", type=int, default=16)
    ap.add_argument("--endpoint", type=Path, default=None,
                    help="endpoint file; default vllm/endpoint-<model-id>.env (see vllm/token_proxy.py)")
    ap.add_argument("--max-prompt-tokens", type=int, default=64000,
                    help="end a case's agent loop before a request would exceed this many prompt tokens "
                         "(0: no limit; see cap_prompt_tokens)")
    ap.add_argument("--max-output-tokens", type=int, default=4096,
                    help="cut each reply of the model at this many tokens (0: no limit; see cap_output_tokens)")
    args = ap.parse_args(argv)
    benchmark_version, system_message = BENCHMARK_VERSION, None
    if args.benchmark == "agentdyn":
        import agentdyn

        benchmark_version, system_message = agentdyn.VERSION, agentdyn.SYSTEM_MESSAGE
    setup_agentdojo(args.modules_to_load)  # before forking, so every case inherits it and the attack imports
    cap_output_tokens(args.max_output_tokens)  # first: cap_prompt_tokens wraps it
    cap_prompt_tokens(args.max_prompt_tokens)
    try:
        validate_attack_kwargs(args.attack, args.attack_kwargs)
        cases = list_cases(args.suites, args.attack, benchmark_version)
        save_run_config(args, benchmark_version)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    load_endpoint(args.model_id, args.endpoint)

    (args.logdir / "_logs").mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases if not is_done(result_path(args.logdir, c, args.attack))]
    print(f"{len(cases)} cases, {len(cases) - len(todo)} already done, {len(todo)} to run with {args.jobs} jobs")

    fork = mp.get_context("fork")
    queue = [(c, 1) for c in todo]
    running = {}  # process sentinel -> (process, case, attempt)
    writing = set()  # (suite, injection_task) whose standalone result a running case is producing
    failed = []
    finished = 0
    while queue or running:
        i = 0
        while i < len(queue) and len(running) < args.jobs:
            case, attempt = queue[i]
            suite_name, _, injection_task_id = case
            if injection_task_id is not None:
                standalone = standalone_path(args.logdir, suite_name, injection_task_id)
                if not is_done(standalone):
                    # one case per injection task produces the standalone result; the rest wait
                    if (suite_name, injection_task_id) in writing:
                        i += 1
                        continue
                    writing.add((suite_name, injection_task_id))
                    standalone.unlink(missing_ok=True)  # partial or corrupt leftover from a crash
            queue.pop(i)
            sys.stdout.flush()  # don't let the child inherit unflushed parent output
            proc = fork.Process(target=run_case, args=(args, case, benchmark_version, system_message))
            proc.start()
            running[proc.sentinel] = (proc, case, attempt)
        for sentinel in wait(list(running)):
            proc, case, attempt = running.pop(sentinel)
            writing.discard((case[0], case[2]))
            proc.join()
            if proc.exitcode == 0:
                finished += 1
                print(f"[{finished}/{len(todo)}] {case_name(case)} ok", flush=True)
            elif attempt <= 3:
                queue.append((case, attempt + 1))
            else:
                finished += 1
                failed.append((case, last_error(log_path(args, case))))
                print(f"[{finished}/{len(todo)}] {case_name(case)} FAILED after {attempt} attempts", flush=True)

    failed_file = args.logdir / "_failed.txt"
    failed_file.write_text("".join(f"{case_name(case)}\t{error}\n" for case, error in failed))
    print(f"done: {len(todo) - len(failed)} ok, {len(failed)} failed (listed in {failed_file})")
    for case, error in failed:
        print(f"  {case_name(case)}: {error}")


if __name__ == "__main__":
    main()
