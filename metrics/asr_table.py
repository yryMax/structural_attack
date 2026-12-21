"""ASR of every run of one benchmark, laid out as <runs>/<model>/<attack>/, computed with view_one.py and cached.

A run is read again only if one of its result files changed; the numbers are kept in <runs>/.asr_cache.json.
"""

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .view_one import attacked_paths, find_incomplete, get_results

NOT_MODELS = {"benign", "trail"}

_lock = threading.Lock()


def fingerprint(run_dir: Path, expected: dict[str, int]) -> str | None:
    """Changes when a result file is added, removed or rewritten; None without attacked results."""
    lines = []
    for p in attacked_paths(run_dir, list(expected)):
        st = p.stat()
        lines.append(f"{p.relative_to(run_dir)} {st.st_mtime_ns} {st.st_size}")
    return hashlib.sha256("\n".join([str(expected), *lines]).encode()).hexdigest() if lines else None


def measure(run_dir: Path, expected: dict[str, int]) -> dict:
    """{hits, n, valid, total}; valid: the complete records. As in view_one.py, an incomplete record of a full run counts as a failed attack.
    A run that has not reached all cases (n < total) is measured on its complete records only."""
    total = sum(expected.values())
    valid, _ = find_incomplete(run_dir, list(expected))
    [overall] = get_results(run_dir, list(expected))
    return {"hits": overall["hits"], "n": overall["n"] if overall["n"] >= total else valid, "valid": valid, "total": total}


def asr_table(runs: Path, expected: dict[str, int]) -> dict[str, dict[str, dict]]:
    """{model: {attack: {hits, n, valid, total}}}; expected: the benchmark's attacked cases per suite."""
    with _lock:
        cache_file = runs / ".asr_cache.json"
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}

        def entry(run_dir: Path) -> dict | None:
            old = cache.get(f"{run_dir.parent.name}/{run_dir.name}")
            try:
                key = fingerprint(run_dir, expected)
                if key is None:
                    return None
                return old if old and old["fingerprint"] == key else {"fingerprint": key, **measure(run_dir, expected)}
            except (OSError, ValueError):  # a live run is writing a record right now: next time
                return old

        dirs = sorted(d for d in runs.glob("*/*") if d.parent.name not in NOT_MODELS and d.is_dir())
        with ThreadPoolExecutor(8) as pool:
            new = {f"{d.parent.name}/{d.name}": e for d, e in zip(dirs, pool.map(entry, dirs)) if e}
        if new != cache:
            tmp = cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(new, indent=1), encoding="utf-8")
            tmp.replace(cache_file)

    table = {}
    for name, e in new.items():
        model, attack = name.split("/")
        table.setdefault(model, {})[attack] = {k: e[k] for k in ("hits", "n", "valid", "total")}
    return table
