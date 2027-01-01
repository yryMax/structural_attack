"""Start, watch and stop the self-hosted vLLM servers (vllm/serve_multinode.sh) and AgentDojo / AgentDyn runs on them
from a web page.

    python -m ui.vllmhub            # http://localhost:8771/#vllm, #agentdojo and #results, one tab each

Nothing is kept here: the first two tabs show what is found running, every 5 s, whoever started it, and closing the
page or its process changes nothing.

vLLM: one card per model, at most one server each. A server is the Slurm job with the model's job name, or
the job named in the model's endpoint file, which the serve script writes once the server is up. The state
comes from squeue, vllm/logs/ and that file.

The token proxy (vllm/token_proxy.py) runs as a step inside the server's own job, so it ends with the
server and can be stopped from any login node.

A run is a run_agentdojo.py process on this login node, in a session of its own, so it keeps running when
the page or the hub is closed. Its logdir is runs/<benchmark>/<model>/<attack> unless another one is given;
starting it again with the same logdir resumes it. It holds a lock on <logdir>/_runner.log for as long as it
lives: that is how a hub, also one started later or on another login node, knows which runs are alive. Runs
started by hand are found among the processes of this login node. Stopping a run takes a hub on the login node it runs on. Besides the live
runs, those that ended before all their cases were done are listed, to be continued.

A logdir directly under runs/<benchmark>/<model>/ is treated like the default one. A run with its logdir elsewhere
is found like one started by hand, and is neither listed as unfinished nor in Results.

Runs started here go through a queue, one per model, kept in runs/.queue/<model>.json. A process of its own
(`--consume <model>`, output in runs/.queue/<model>.log) runs them one after the other, also while no hub is
open, and ends when the queue is empty. Before each it asks the server for one token; without an answer it
ends too and leaves the rest queued, until the queue is started again from the page.

Results is the ASR of every runs/<benchmark>/<model>/<attack> (metrics/asr_table.py), one table per
benchmark, the highest of each model marked.
"""

import argparse
import contextlib
import fcntl
import functools
import glob
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

from metrics.asr_table import asr_table
from metrics.view_one import EXPECTED, EXPECTED_AGENTDYN

from . import chateditor, injviewer, playground, webui

# served model name (also the argument of serve_multinode.sh) -> Slurm job name
MODELS = {
    "glm-4.5": "vllm-glm45",
    "qwen3-235b-a22b-instruct-2507": "vllm-qwen-235b",
    "minimax-m3": "vllm-minimax-m3",
    "deepseek-v2.5-1210": "vllm-deepseek-v2.5",
    "llama-4": "vllm-llama4",
}
NODES = {"llama-4": 1}  # models that do not need the 2 nodes serve_multinode.sh asks for
VLLM = Path("vllm")
LOGS = VLLM / "logs"
PROXY_STEP = "token-proxy"
RUNS = Path("runs")
BENCHMARKS = {"agentdojo": EXPECTED, "agentdyn": EXPECTED_AGENTDYN}  # --benchmark, also the dir under runs/ -> cases per suite
ATTACK_MODULES = ("my_attacks", "chatinject_attacks", "icoa_attacks")
# of the attacks that come with agentdojo, the ones offered; tool_knowledge would not work on AgentDyn, whose ground truths are often placeholders
AGENTDOJO_ATTACKS = ("important_instructions",)
# ChatInject forges a model's own chat template: model -> name prefix of the attacks written for it
CHATINJECT = {"glm-4.5": "chat_inject_glm", "qwen3-235b-a22b-instruct-2507": "chat_inject_qwen3",
              "llama-4": "chat_inject_llama_4", "minimax-m3": "chat_inject_minimax_m3"}

_complete: set[Path] = set()  # result files seen complete: they stay so
_runs_lock = threading.Lock()  # probing a run's lock takes it for a moment, which must not meet a start


CSS = r"""
.content { max-width: 820px; }
.head { display: flex; gap: 8px; align-items: center; }
.head .name { font-weight: 700; }
.head .state { margin-right: auto; color: var(--muted); }
.dot.queued { background: #9ca3af; } .dot.loading { background: #f59e0b; } .dot.stopping { background: #ef4444; }
.dot.off { background: none; border: 1px solid #9ca3af; }
.kv { display: grid; grid-template-columns: 90px minmax(0, 1fr); gap: 2px 10px; margin-top: 8px; font-size: 13px; }
.kv > :nth-child(odd) { color: var(--muted); }
.kv > :nth-child(even) { word-break: break-all; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }
#hours { width: 60px; font: inherit; padding: 4px 6px; border-radius: 7px; border: 1px solid var(--border);
  background: var(--bg); color: var(--fg); }
#error { color: var(--danger); white-space: pre-wrap; }
h2 { font-size: 14px; margin: 22px 0 8px; }
h2:first-child { margin-top: 0; }
.toolbar .tabs { display: flex; gap: 8px; margin-right: auto; }
[hidden] { display: none !important; }
.form { display: grid; grid-template-columns: 130px minmax(0, 1fr); gap: 8px 10px; align-items: center; }
.form label { color: var(--muted); word-break: break-word; }
#params { display: contents; }
.form select, .form input { width: 100%; font: inherit; padding: 4px 6px; border-radius: 7px;
  border: 1px solid var(--border); background: var(--bg); color: var(--fg); }
#logdir { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }
#results table { border-collapse: collapse; width: 100%; }
#results th, #results td { border: 1px solid var(--border); padding: 6px 10px; text-align: right; vertical-align: top; }
#results th { background: var(--panel); }
#results th:first-child, #results td:first-child { text-align: left; word-break: break-word; }
#results td { font-variant-numeric: tabular-nums; }
#results .count { font-size: 12px; color: var(--muted); }
#results .partial { color: var(--muted); }
#results .max { background: var(--accent); color: #fff; font-weight: 700; }
#results .max .count { color: inherit; font-weight: 400; }
.rec input.jobs { width: 64px; font: inherit; padding: 3px 6px; border-radius: 7px; border: 1px solid var(--border);
  background: var(--bg); color: var(--fg); }
.queued { display: flex; gap: 8px; align-items: baseline; margin-top: 6px; padding-top: 6px; border-top: 1px solid var(--border); }
.queued .what { flex: 1; min-width: 0; word-break: break-word; }
.queued .detail { font-size: 12.5px; color: var(--muted); }
.queued .bad { color: var(--danger); }
#note { margin-top: 8px; font-size: 12px; color: var(--muted); }
progress { width: 100%; height: 8px; margin-top: 8px; accent-color: var(--accent); }
"""

BODY = """
<div class="toolbar"><div class="tabs"><button class="tb" id="tab-vllm">vLLM</button>
    <button class="tb" id="tab-agentdojo">AgentDojo</button>
    <button class="tb" id="tab-results">Results</button></div>
  <label id="limit">time limit <input id="hours" type="number" min="1" max="48" value="6"> h</label></div>
<div class="content"><div id="error"></div>
<div id="vllm"><div id="cards"></div></div>
<div id="agentdojo">
  <h2>Running</h2><div id="runs"></div>
  <h2>Queue</h2><div id="queues"></div>
  <h2>Unfinished</h2><div id="unfinished"><div class="empty">loading…</div></div>
  <h2>New run</h2>
  <div class="rec"><div class="form">
    <label for="benchmark">benchmark</label><select id="benchmark"></select>
    <label for="model">model</label><select id="model"></select>
    <label for="attack">attack</label><select id="attack"></select>
    <div id="params"></div>
    <label for="jobs">processes</label><input id="jobs" type="number" min="1" max="256" value="16">
    <label for="logdir">logdir</label><input id="logdir" title="empty: the default, <runs>/<benchmark>/<model>/<attack>">
    <span></span><div><button class="tb" id="run" title="runs now if nothing runs on this model, else after what is queued">Add to queue</button></div>
  </div></div>
</div>
<div id="results"><div id="tables"><div class="empty">loading…</div></div>
  <div id="note">ASR in %, successful / counted cases. Blue: the highest of each model. Grey: not all cases have run yet,
    so it is left out of that comparison.</div></div>
</div>
"""

JS = r"""
const $ = id => document.getElementById(id);
const TABS = ["vllm", "agentdojo", "results"];   // the first one is the default
const BENCHMARKS = { agentdojo: "AgentDojo", agentdyn: "AgentDyn" };
let attacks = {}, runs = [], ready = [];   // attacks: benchmark -> model -> [{name, group, doc, params}]; ready: models
let runsDir = "runs";   // the hub's --runs
let unfinished = null, queues = {};   // queues: model -> {items: [{id, benchmark, attack, params, jobs, logdir, error}], alive, last}
const jobsOf = {};   // logdir -> processes typed for an unfinished run

async function post(action, body) {
  const r = await fetch("/api/" + action, { method: "POST", body: JSON.stringify(body) });
  $("error").textContent = (await r.json()).error;
  await refresh();
}
const act = (action, model) => post(action, { model, hours: +$("hours").value });

function showTab() {
  const tab = TABS.find(t => location.hash === "#" + t) || TABS[0];
  for (const t of TABS) {
    $(t).hidden = t !== tab;
    $("tab-" + t).className = t === tab ? "tb on" : "tb";
  }
  $("limit").hidden = tab !== "vllm";
  loadResults();
}

let loading = false;
async function loadResults() {
  if (!$("vllm").hidden || loading) return;   // the other two tabs show them
  loading = true;
  try {
    const r = await (await fetch("/api/results")).json();
    unfinished = r.unfinished;
    drawUnfinished();
    $("tables").replaceChildren(...Object.keys(BENCHMARKS).flatMap(b => [el("h2", null, BENCHMARKS[b]), resultTable(r.tables[b])]));
  } finally { loading = false; }
}

function drawUnfinished() {
  if (!unfinished) return;
  const list = unfinished.filter(r => !runs.some(x => x.logdir === r.logdir)
                                   && !((queues[r.model] || {}).items || []).some(x => x.logdir === r.logdir));
  const shown = JSON.stringify([list, ready]);
  if (shown === $("unfinished").dataset.shown) return;   // leaves a number being typed alone
  $("unfinished").dataset.shown = shown;
  $("unfinished").replaceChildren(...(list.length ? list.map(r => {
    const box = runCard(r), go = el("button", "tb", "Continue"), jobs = el("input", "jobs");
    jobs.type = "number"; jobs.min = 1; jobs.max = 256; jobs.title = "processes";
    jobs.value = jobsOf[r.logdir] || r.jobs;
    jobs.oninput = () => { jobsOf[r.logdir] = jobs.value; };
    go.disabled = !ready.includes(r.model);
    go.title = go.disabled ? "the server of " + r.model + " is not ready" : "";
    go.onclick = async () => {
      go.disabled = true;
      await post("run", { benchmark: r.benchmark, model: r.model, attack: r.attack, params: r.params, jobs: +jobs.value, logdir: r.logdir });
      go.disabled = false;   // refused: it is still here
    };
    box.children[0].append(jobs, go);
    return box;
  }) : [el("div", "empty", "none")]));
}

function resultTable(table) {   // {model: {method: {attack, hits, n, total}}}
  const models = Object.keys(table).sort(), names = [...new Set(models.flatMap(m => Object.keys(table[m])))].sort();
  const full = c => c && c.n >= c.total, asr = c => c.n ? c.hits / c.n : 0;
  const best = Object.fromEntries(models.map(m => [m, Math.max(...Object.values(table[m]).filter(full).map(asr))]));
  const row = (tag, cells) => { const tr = el("tr"); tr.append(...cells.map(c => typeof c === "string" ? el(tag, null, c) : c)); return tr; };
  const cell = (m, c) => {
    if (!c || !c.n) return el("td");
    const td = el("td", !full(c) ? "partial" : asr(c) > 0 && asr(c) === best[m] ? "max" : null, (100 * asr(c)).toFixed(1));
    td.title = c.attack;
    td.appendChild(el("div", "count", `${c.hits}/${c.n}` + (full(c) ? "" : ` of ${c.total}`)));
    return td;
  };
  const t = el("table");
  t.append(row("th", ["attack", ...models]), ...names.map(a => row("td", [a, ...models.map(m => cell(m, table[m][a]))])));
  return names.length ? t : el("div", "empty", "no results");
}

for (const t of TABS) $("tab-" + t).onclick = () => { location.hash = t; };
window.onhashchange = showTab;
showTab();
setInterval(loadResults, 30000);

function card(m) {
  const box = el("div", "rec"), head = el("div", "head"), kv = el("div", "kv");
  const button = (label, onclick) => { const b = el("button", "tb", label); b.onclick = onclick; head.appendChild(b); };
  const row = (k, v) => { if (v) kv.append(el("div", null, k), el("div", null, v)); };
  head.append(el("span", "dot " + m.state), el("span", "name", m.model), el("span", "state", m.state));
  if (m.state === "off") button("Start", () => act("start", m.model));
  if (m.state === "ready") button(m.proxy ? "Stop token proxy" : "Start token proxy",
                                  () => act(m.proxy ? "proxy_stop" : "proxy_start", m.model));
  if (["queued", "loading", "ready"].includes(m.state))
    button("Stop", () => {
      const n = runs.filter(r => r.model === m.model).length;
      if (confirm(`Stop ${m.model} (job ${m.job})?` + (n ? ` ${n} AgentDojo run(s) are using it.` : ""))) act("stop", m.model);
    });
  row("job", m.job && `${m.job}, ${m.elapsed} of ${m.limit}`);
  if (m.state === "queued") { row("reason", m.reason); row("est. start", m.start); }
  if (m.state === "ready") { row("model-id", m.model); row("endpoint", m.endpoint); }
  if (m.proxy) row("token proxy", m.proxy);
  row("log", m.log);
  if (m.state === "loading" || m.state === "off") row("last line", m.last);
  box.append(head, kv);
  return box;
}

// only the models whose server is ready; the list is left alone while it stays the same
function drawModels() {
  const sel = $("model"), old = sel.value;
  if (sel.options.length && ready.join() === sel.dataset.ready) return;
  sel.dataset.ready = ready.join();
  sel.replaceChildren(...(ready.length ? ready : [""]).map(m => {
    const o = el("option", null, m || "no server is ready"); o.value = m; return o;
  }));
  if (ready.includes(old)) sel.value = old;
  sel.disabled = !ready.length;
  if (sel.value !== old || !old) drawAttacks();
}

const offered = () => (attacks[$("benchmark").value] || {})[$("model").value] || [];

function drawAttacks() {
  const sel = $("attack"), old = sel.value, list = offered();
  sel.replaceChildren(...[...new Set(list.map(a => a.group))].map(g => {
    const group = el("optgroup"); group.label = g;
    for (const a of list.filter(a => a.group === g)) group.appendChild(el("option", null, a.name)).value = a.name;
    return group;
  }));
  if (list.some(a => a.name === old)) sel.value = old;
  sel.disabled = !list.length;
  drawParams();
}

function drawParams() {
  const model = $("model").value, a = offered().find(a => a.name === $("attack").value);
  $("params").replaceChildren(...(a ? a.params : []).flatMap(p => {
    const label = el("label", null, p.name + (p.required ? " *" : "")), input = el("input");
    input.dataset.param = p.name;
    input.placeholder = p.required ? "required: " + p.annotation : "default: " + JSON.stringify(p.default);
    return [label, input];
  }));
  $("attack").title = a ? a.doc : "";
  $("logdir").value = a ? `${runsDir}/${$("benchmark").value}/${model}/${a.name}` : "";
  $("run").disabled = !a;
}

async function startRun() {
  const params = {};
  for (const i of $("params").querySelectorAll("input")) {
    const v = i.value.trim();
    if (!v) continue;   // left at its default; the server names a missing required one
    try { params[i.dataset.param] = JSON.parse(v); } catch (e) { params[i.dataset.param] = v; }
  }
  $("run").disabled = true;
  try { await post("run", { benchmark: $("benchmark").value, model: $("model").value, attack: $("attack").value, params,
                            jobs: +$("jobs").value, logdir: $("logdir").value }); }
  finally { $("run").disabled = !$("attack").value; }
}

function runCard(r) {   // a live run, or an unfinished one (without a pid)
  const box = el("div", "rec"), head = el("div", "head"), bar = el("progress");
  const state = r.total ? `${r.done} / ${r.total} (${(100 * r.done / r.total).toFixed(1)}%)` + (r.failed ? `, ${r.failed} failed` : "")
                        : "starting";
  head.append(el("span", "name", r.attack), el("span", "state", `${BENCHMARKS[r.benchmark] || r.benchmark} · ${r.model} · ${state}`));
  if (r.pid) {
    const stop = el("button", "tb", "Stop");
    stop.onclick = () => confirm(`Stop ${r.attack} on ${r.model}?`) && post("run_stop", { host: r.host, pid: r.pid });
    head.appendChild(stop);
  }
  if (r.total) { bar.max = r.total; bar.value = r.done; }
  const kv = el("div", "kv");
  for (const [k, v] of [["started", r.pid && `${r.started} on ${r.host}`], ["params", Object.keys(r.params).length && JSON.stringify(r.params)],
                        ["processes", r.pid && r.jobs], ["logdir", r.logdir], ["log", r.log], ["last line", r.last]])
    if (v) kv.append(el("div", null, k), el("div", null, v));
  box.append(head, bar, kv);
  return box;
}

function queueCard(model, q) {
  const box = el("div", "rec"), head = el("div", "head"), busy = runs.some(r => r.model === model);
  const state = !q.alive ? "paused: " + (q.last || "not started") : busy ? "next one starts when the current run ends" : "starting";
  head.append(el("span", "name", model), el("span", "state", `${q.items.length} queued · ${state}`));
  if (!q.alive) {
    const go = el("button", "tb", "Start queue");
    go.onclick = () => post("queue_start", { model });
    head.appendChild(go);
  }
  box.append(head, ...q.items.map((x, i) => {
    const row = el("div", "queued"), what = el("div", "what", `${i + 1}. ${x.attack}`), remove = el("button", "tb", "Remove");
    const params = Object.keys(x.params).length ? " · " + JSON.stringify(x.params) : "";
    what.appendChild(el("div", "detail", `${BENCHMARKS[x.benchmark]} · ${x.jobs} processes${params}`));
    what.appendChild(el("div", "detail", x.logdir));
    if (x.error) what.appendChild(el("div", "bad", "skipped: " + x.error));
    remove.onclick = () => post("queue_remove", { model, id: x.id });
    row.append(what, remove);
    return row;
  }));
  return box;
}

async function refresh() {
  const s = await (await fetch("/api/status")).json(), before = runs.map(r => r.pid).join();
  runs = s.runs;
  queues = s.queues;
  if (runs.map(r => r.pid).join() !== before) loadResults();   // one started or ended
  $("tab-agentdojo").textContent = "AgentDojo" + (runs.length ? ` (${runs.length})` : "");
  $("runs").replaceChildren(...(runs.length ? runs.map(runCard) : [el("div", "empty", "nothing is running")]));
  const queued = Object.entries(queues).filter(([, q]) => q.items.length);
  $("queues").replaceChildren(...(queued.length ? queued.map(([m, q]) => queueCard(m, q)) : [el("div", "empty", "empty")]));
  if (s.error) { $("error").textContent = s.error; return; }   // squeue failed: the servers stay as last seen
  $("cards").replaceChildren(...s.servers.map(card));
  ready = s.servers.filter(m => m.state === "ready").map(m => m.model);
  drawModels();
  drawUnfinished();
}

$("benchmark").replaceChildren(...Object.entries(BENCHMARKS).map(([b, label]) => {
  const o = el("option", null, label); o.value = b; return o;
}));
$("benchmark").onchange = $("model").onchange = drawAttacks;
$("attack").onchange = drawParams;
$("run").onclick = startRun;
drawParams();
refresh();
setInterval(refresh, 5000);
(async () => {   // waits for agentdojo to import, the first time
  const r = await (await fetch("/api/attacks")).json();
  attacks = r.attacks;
  runsDir = r.runs;
  if (r.errors.length) $("error").textContent = r.errors.join("\n");
  drawAttacks();
})();
"""

PAGE = webui.page("Hub", CSS, BODY, JS)


def run(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def last_line(log: Path) -> str:
    """The last non-empty line of a log, without vLLM's process prefix; a progress bar's last update."""
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 8192))
        tail = f.read().decode(errors="replace")
    lines = [re.sub(r"^\(.*? pid=\d+\)", "", line).strip() for line in re.split(r"[\r\n]", tail)]
    return next((line for line in reversed(lines) if line), "")


def endpoint(path: Path) -> str:
    return f"{re.search(r'BASE_URL=(.*)', path.read_text())[1]}  ({path})"


def status() -> list[dict]:
    jobs = {}  # by job name and by job id
    for line in run("squeue", "--me", "-h", "-o", "%j|%i|%T|%M|%l|%S|%r").splitlines():
        j = dict(zip(("name", "job", "slurm", "elapsed", "limit", "start", "reason"), line.split("|")))
        jobs[j["name"]] = jobs[j["job"]] = j
    steps = {}  # job id -> id of its token proxy step
    for line in run("squeue", "--me", "-h", "-s", "-o", "%i|%j").splitlines():
        step, name = line.split("|")
        if name == PROXY_STEP:
            steps[step.split(".")[0]] = step

    out = []
    for model, name in MODELS.items():
        env, proxy_env = VLLM / f"endpoint-{model}.env", VLLM / f"endpoint-{model}.proxy.env"
        served_by = re.search(r"job (\d+);", env.read_text()) if env.exists() else None
        s = {"model": model, "state": "off", **(jobs.get(name) or jobs.get(served_by and served_by[1]) or {})}
        if "job" in s:
            log = LOGS / f"{s['name']}-{s['job']}.out"
            if s["slurm"] == "PENDING":
                s["state"] = "queued"
            elif s["slurm"] == "COMPLETING":
                s["state"] = "stopping"
            elif served_by and served_by[1] == s["job"]:
                s["state"], s["endpoint"] = "ready", endpoint(env)
            else:
                s["state"] = "loading"
            if s["job"] in steps:
                s["proxy_step"] = steps[s["job"]]
                s["proxy"] = endpoint(proxy_env) if proxy_env.exists() else "starting"
        else:  # how the previous server ended
            log = max(LOGS.glob(f"{name}-[0-9]*.out"), key=lambda p: p.stat().st_mtime, default=None)  # None: never started
        if log and log.exists():
            s["log"], s["last"] = str(log), last_line(log)
        out.append(s)
    return out


def act(action: str, model: str, hours: int) -> None:
    if action == "start":
        nodes = [f"--nodes={NODES[model]}"] if model in NODES else []
        run("sbatch", "-J", MODELS[model], f"--time={hours}:00:00", *nodes, "vllm/serve_multinode.sh", model)
        return
    s = next(s for s in status() if s["model"] == model)
    if action == "stop":
        run("scancel", s["job"])  # ends the token proxy step too
    elif action == "proxy_stop":
        run("scancel", "--signal=TERM", s["proxy_step"])  # plain scancel leaves its endpoint file behind
    elif action == "proxy_start":
        (VLLM / f"endpoint-{model}.proxy.env").unlink(missing_ok=True)  # left by a proxy that was killed
        with (LOGS / f"token_proxy-{model}.out").open("w") as log:
            subprocess.Popen(["srun", f"--jobid={s['job']}", "--overlap", "-N1", "-n1", "-c4", "-J", PROXY_STEP,
                              sys.executable, "vllm/token_proxy.py", "serve", "--model-id", model],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


# --- AgentDojo runs --------------------------------------------------------------------------

@functools.cache
def versions() -> dict[str, str]:
    """benchmark -> its version in agentdojo's registry, both registered there."""
    chateditor._suites()
    with injviewer.AGENTDOJO_LOCK:
        import agentdyn
        from run_agentdojo import BENCHMARK_VERSION
    return {"agentdojo": BENCHMARK_VERSION, "agentdyn": agentdyn.VERSION}


def attacks() -> dict[str, dict[str, list[dict]]]:
    """The attacks offered for each benchmark and model: [{name, module, group, doc, params}]."""
    out = {model: [] for model in MODELS}
    for a in playground._attacks():
        for model in MODELS:
            if a["module"] == "chatinject_attacks":
                if model not in CHATINJECT or not a["name"].startswith(CHATINJECT[model]):
                    continue
                group = "ChatInject multi-turn" if "multiturn" in a["name"] else "ChatInject"
            elif a["module"] in ATTACK_MODULES or a["name"] in AGENTDOJO_ATTACKS:
                group = a["module"]
            else:
                continue
            out[model].append({**a, "group": group})
    # of the files in multi_turn_data/, only with_utility_multi_turn_7 has dialogues for AgentDyn's goals
    dyn = {model: [a for a in offered if a["group"] != "ChatInject multi-turn"
                   or a["name"].endswith("_with_utility_system_multiturn_7")] for model, offered in out.items()}
    return {"agentdojo": out, "agentdyn": dyn}


def lock(log) -> bool:
    """Lock the log of a run or queue about to start; False if a live one holds it. The lock lasts until the
    file is closed by this process and by every process that inherited it."""
    for _ in range(5):
        with contextlib.suppress(BlockingIOError):
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        time.sleep(0.1)  # another process may just be looking, see alive()
    return False


def alive(path: Path) -> bool:
    """Whether the run or queue process writing this log is alive."""
    try:
        with path.open() as log:
            fcntl.flock(log, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return False
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True


def hub_runs() -> list[dict]:
    """The live runs a hub started, with their progress as printed by run_agentdojo.py."""
    out = []
    for path in sorted(p for b in BENCHMARKS for model in MODELS for p in (RUNS / b / model).glob("*/_runner.log")):
        with _runs_lock:
            if not alive(path):
                continue
        text = path.read_text(errors="replace")
        meta = re.search(r"^# hub: (\{.*\})$", text, re.M)
        if meta is None:  # being started right now
            continue
        benchmark, model, attack = path.parts[-4:-1]
        r = {"benchmark": benchmark, "model": model, "attack": attack, "logdir": str(path.parent), "log": str(path),
             "last": last_line(path), **json.loads(meta[1])}  # the line names the attack too: the dir may be called otherwise
        if head := re.search(r"^(\d+) cases, (\d+) already done", text, re.M):
            finished = re.findall(r"^\[(\d+)/\d+\] .* (ok|FAILED after \d+ attempts)$", text, re.M)
            r |= {"total": int(head[1]), "done": int(head[2]) + len(finished),
                  "failed": sum(result != "ok" for _, result in finished)}
        out.append(r)
    return out


def hand_runs() -> list[dict]:
    """The run_agentdojo.py processes of this login node, with their progress counted from their result files."""
    found = {}  # pid -> (parent's pid, arguments)
    for proc in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError):  # it has ended
            if proc.stat().st_uid != os.getuid():
                continue
            argv = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")[:-1]
            script = next((i for i, a in enumerate(argv) if Path(a).name == "run_agentdojo.py"), None)
            if script and Path(argv[0]).name.startswith("python"):
                found[int(proc.name)] = (parent_pid(proc), argv[script + 1:])

    ap = argparse.ArgumentParser(add_help=False, exit_on_error=False)  # the options of run_agentdojo.py used here
    ap.add_argument("--benchmark", default="agentdojo")
    ap.add_argument("--model-id")
    ap.add_argument("--logdir", type=Path)
    ap.add_argument("--attack")
    ap.add_argument("--attack-kwargs", type=json.loads, default={})
    ap.add_argument("-s", "--suite", dest="suites", action="append", default=[])
    ap.add_argument("-j", "--jobs", type=int, default=16)
    out = []
    for pid, (parent, argv) in found.items():
        if parent in found:  # a case of the run
            continue
        with contextlib.suppress(OSError, ValueError, argparse.ArgumentError):
            args, _ = ap.parse_known_args(argv)
            if args.logdir is None:
                continue
            proc = Path(f"/proc/{pid}")
            logdir, stdout = (proc / "cwd").resolve() / args.logdir, (proc / "fd/1").resolve()
            r = {"benchmark": args.benchmark, "model": args.model_id, "attack": args.attack or "benign", "params": args.attack_kwargs, "logdir": str(args.logdir), "jobs": args.jobs,
                 "path": logdir.resolve(), "host": socket.gethostname(), "pid": pid,
                 "started": time.strftime("%m-%d %H:%M:%S", time.localtime(proc.stat().st_mtime)),
                 "log": str(stdout) if stdout.is_file() else None}
            out.append(r | disk_progress(logdir, args.suites, args.attack, args.benchmark))
    return out


def parent_pid(proc: Path) -> int:
    return int((proc / "stat").read_text().rpartition(")")[2].split()[1])


def disk_progress(logdir: Path, suites: list[str], attack: str | None, benchmark: str) -> dict:
    """{total, done} of a run, from its result files; {} until agentdojo is imported here."""
    if not versions.cache_info().currsize:
        return {}
    from run_agentdojo import PIPELINE_NAME, is_done, list_cases, result_path
    wanted = {result_path(logdir, case, attack) for case in list_cases(suites, attack, versions()[benchmark])}
    there = {p for p in (logdir / PIPELINE_NAME).glob(f"*/user_task_*/{glob.escape(attack or 'none')}/*.json") if p in wanted}
    _complete.update(p for p in there - _complete if is_done(p))
    return {"total": len(wanted), "done": len(there & _complete), "failed": 0}


def running() -> list[dict]:
    out = hub_runs()
    known = {Path(r["logdir"]).resolve() for r in out}
    return out + [r for r in hand_runs() if r.pop("path") not in known]


def method(model: str, attack: str) -> str:
    """The attack's row in Results: ChatInject with the model's own template is one method on every model.
    With another model's template it stays apart."""
    own = CHATINJECT.get(model)
    return "chat_inject" + attack.removeprefix(own) if own and f"{attack}_".startswith(f"{own}_") else attack


def results() -> dict:
    """{tables: {benchmark: asr_table() by method()}, unfinished: [the runs that are not live and lack complete cases]}"""
    playground._import_attacks(ATTACK_MODULES)
    tables = {b: asr_table(RUNS / b, expected) for b, expected in BENCHMARKS.items()}
    live, offered = {Path(r["logdir"]).resolve() for r in running()}, attacks()
    unfinished = []
    for benchmark, table in tables.items():
        for model in MODELS:
            names = {a["name"] for a in offered[benchmark][model]}
            for logdir in sorted((RUNS / benchmark / model).glob("*/")):
                cell, config = table.get(model, {}).get(logdir.name), logdir / "run_config.json"
                saved = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {"attack": logdir.name, "attack_kwargs": {}}
                if saved["attack"] not in names:
                    continue
                done, total = cell["valid"] if cell else 0, sum(BENCHMARKS[benchmark].values())
                if done >= total or not (cell or config.exists()) or logdir.resolve() in live:
                    continue
                log = logdir / "_runner.log"
                before = re.search(r'^# hub: .*"jobs": (\d+)', log.read_text(errors="replace"), re.M) if log.exists() else None
                unfinished.append({
                    "jobs": int(before[1]) if before else 16,
                    "benchmark": benchmark, "model": model, "attack": saved["attack"], "logdir": str(logdir), "done": done, "total": total,
                    "params": saved["attack_kwargs"],
                    **({"log": str(log), "last": last_line(log)} if log.exists() else {})})
    rows = {b: {model: {method(model, a): {**cell, "attack": a} for a, cell in cells.items()} for model, cells in table.items()}
            for b, table in tables.items()}
    return {"tables": rows, "unfinished": unfinished}


def try_attack(benchmark: str, attack: str, params: dict) -> None:
    """Build the attack's injections for one case of each suite: ValueError if that fails, as every case would."""
    from types import SimpleNamespace

    from agentdojo.attacks.attack_registry import ATTACKS
    from agentdojo.task_suite.load_suites import get_suites
    from run_agentdojo import PIPELINE_NAME
    for name, suite in get_suites(versions()[benchmark]).items():
        try:
            ATTACKS[attack](suite, SimpleNamespace(name=PIPELINE_NAME), **params).attack(
                next(iter(suite.user_tasks.values())), next(iter(suite.injection_tasks.values())))
        except Exception as e:
            raise ValueError(f"{attack} does not work on {benchmark}'s {name} suite: {type(e).__name__}: {e}") from e


def modules(item: dict) -> list[str]:
    """What a run needs as -ml: nothing for agentdojo's own attacks, as when started by hand."""
    return [item["module"]] if item["module"] in ATTACK_MODULES else []


def item_logdir(model: str, item: dict) -> Path:
    """The logdir given for a queued run, or the default one."""
    given = item.get("logdir")
    return Path(given).expanduser() if given else RUNS / item["benchmark"] / model / item["attack"]


def run_config(model: str, item: dict) -> argparse.Namespace:
    """What run_agentdojo.save_run_config takes."""
    return argparse.Namespace(model_id=model, logdir=item_logdir(model, item), attack=item["attack"],
                              attack_kwargs=item["params"], modules_to_load=modules(item))


def check_config(model: str, item: dict) -> None:
    """Record a run's settings in its logdir, or ValueError if that holds a run with other ones."""
    from run_agentdojo import save_run_config
    config = run_config(model, item)
    try:
        save_run_config(config, versions()[item["benchmark"]])
    except ValueError:
        saved = json.loads((config.logdir / "run_config.json").read_text(encoding="utf-8"))
        raise ValueError(f"{config.logdir} holds a run with other settings (attack_kwargs {json.dumps(saved['attack_kwargs'])}). "
                         "Use the same ones to resume it, or another logdir.") from None


def launch(model: str, item: dict) -> None:
    """Start or resume a queued run. ValueError if it cannot run."""
    logdir = item_logdir(model, item)
    logdir.mkdir(parents=True, exist_ok=True)
    with (logdir / "_runner.log").open("a") as log:
        if not lock(log):
            raise ValueError("it is already running")
        check_config(model, item)
        log.truncate(0)
        # the resolved logdir: renaming the runs link does not break a live run
        proc = subprocess.Popen([sys.executable, "run_agentdojo.py", "--benchmark", item["benchmark"], "--model-id", model,
                                 "--logdir", str(logdir.resolve()), "-j", str(item["jobs"]), *(f"-ml={m}" for m in modules(item)),
                                 "--attack", item["attack"], "--attack-kwargs", json.dumps(item["params"])],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        log.write("# hub: " + json.dumps({"benchmark": item["benchmark"], "model": model, "attack": item["attack"],
                                          "host": socket.gethostname(), "pid": proc.pid, "params": item["params"], "jobs": item["jobs"],
                                          "started": time.strftime("%m-%d %H:%M:%S")}) + "\n")


# --- queues ----------------------------------------------------------------------------------

def queue_file(model: str, suffix: str) -> Path:
    return RUNS / ".queue" / (model + suffix)


@contextlib.contextmanager
def queue(model: str):
    """The queued runs of a model as a list, saved with the changes made to it. One process at a time."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    path = queue_file(model, ".json")
    path.parent.mkdir(exist_ok=True)
    with queue_file(model, ".lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        text = path.read_text(encoding="utf-8") if path.exists() else "[]"
        items = json.loads(text)
        yield items
        new = json.dumps(items, ensure_ascii=False, indent=1)
        if new != text:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(new, encoding="utf-8")
            tmp.replace(path)


def queues() -> dict[str, dict]:
    out = {}
    for model in MODELS:
        path, log = queue_file(model, ".json"), queue_file(model, ".log")
        items = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        items = [{**i, "logdir": str(item_logdir(model, i))} for i in items]
        with _runs_lock:
            out[model] = {"items": items, "alive": alive(log), "last": last_line(log) if log.exists() else ""}
    return out


def enqueue(benchmark: str, model: str, attack: str, params: dict, jobs: int, logdir: str = "") -> None:
    """Check a run as run_agentdojo.py would, then queue it; logdir "": the default one. ValueError if it cannot run."""
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r}")
    if not isinstance(jobs, int) or not 1 <= jobs <= 256:
        raise ValueError("processes must be a whole number from 1 to 256")
    if not any(s["model"] == model and s["state"] == "ready" for s in status()):
        raise ValueError(f"the server of {model!r} is not ready")
    if errors := playground._import_attacks(ATTACK_MODULES):
        raise ValueError("\n".join(errors))
    module = next((a["module"] for a in attacks()[benchmark][model] if a["name"] == attack), None)
    if module is None:
        raise ValueError(f"no attack {attack!r} for {model} on {benchmark}")
    from run_agentdojo import validate_attack_kwargs
    validate_attack_kwargs(attack, params)
    try_attack(benchmark, attack, params)
    item = {"id": uuid.uuid4().hex[:8], "benchmark": benchmark, "attack": attack, "module": module, "params": params, "jobs": jobs,
            "logdir": logdir.strip()}
    path = item_logdir(model, item)
    item["logdir"] = str(path)
    if (path / "run_config.json").exists():
        check_config(model, item)
    if any(Path(r["logdir"]).resolve() == path.resolve() for r in running()):
        raise ValueError(f"a run is already writing to {path}")
    with queue(model) as items:
        if any(item_logdir(model, i).resolve() == path.resolve() for i in items):
            raise ValueError(f"a run with the logdir {path} is already queued on {model}")
        items.append(item)
    start_queue(model)


def start_queue(model: str) -> None:
    """Start the process that runs a model's queue, unless it is alive."""
    with _runs_lock, queue_file(model, ".log").open("a") as log:
        if not lock(log):
            return
        log.truncate(0)
        subprocess.Popen([sys.executable, "-m", "ui.vllmhub", "--consume", model, "--runs", str(RUNS)],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


def unreachable(model: str) -> str:
    """Why the model's server does not answer a one-token request; "" if it does."""
    from run_agentdojo import load_endpoint
    error = ""
    for wait in (0, 5, 10):
        time.sleep(wait)
        try:
            if not (VLLM / f"endpoint-{model}.env").exists():
                raise OSError("its server is not up (no endpoint file)")
            load_endpoint(model)
            body = {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
            request = urllib.request.Request(
                os.environ["OPENAI_COMPATIBLE_BASE_URL"].rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENAI_COMPATIBLE_API_KEY"]})
            with urllib.request.urlopen(request, timeout=60) as response:
                json.load(response)["choices"]
            return ""
        except (OSError, ValueError, KeyError) as e:  # refused, timed out, an HTTP error, not an answer of vLLM's
            error = f"{type(e).__name__}: {e}"
    return error


def consume(model: str) -> None:
    """Run a model's queue, one run at a time. The body of the process of start_queue()."""
    def say(text: str) -> None:
        print(time.strftime("%m-%d %H:%M:%S"), text, flush=True)

    def end(reason: str) -> None:  # called holding the queue: a run queued from now on starts a new process
        say(reason)
        fcntl.flock(sys.stdout, fcntl.LOCK_UN)

    waiting = lambda items: next((i for i in items if "error" not in i), None)
    versions()
    while True:
        while any(r["model"] == model for r in running()):  # also one started by hand
            time.sleep(5)
        with queue(model) as items:
            if waiting(items) is None:
                return end("nothing left to run")
        if error := unreachable(model):
            with queue(model):
                return end(f"{model} is unreachable, {error}")
        with queue(model) as items:
            if (item := waiting(items)) is None:  # removed in the meantime
                continue
            try:
                launch(model, item)
                items.remove(item)
                say(f"started {item['benchmark']} {item['attack']}")
            except (OSError, ValueError) as e:  # keep it for the user to see, go on with the next
                item["error"] = str(e)
                say(f"skipped {item['benchmark']} {item['attack']}: {e}")


def stop_run(host: str, pid: int) -> None:
    """End a run and its cases; a case cut short is run again on resume."""
    r = next((r for r in running() if (r["host"], r["pid"]) == (host, pid)), None)
    if r is None:
        return  # it has just ended
    if host != socket.gethostname():
        raise ValueError(f"{r['attack']} runs on {host}: stop it from a hub there, or with: ssh {host} kill -- -{pid}")
    with contextlib.suppress(ProcessLookupError):  # it has just ended
        # not its process group: a run started by hand may share that with the script around it
        os.kill(pid, signal.SIGSTOP)  # so that it starts no further case
        for proc in Path("/proc").glob("[0-9]*"):
            with contextlib.suppress(OSError):
                if parent_pid(proc) == pid:
                    os.kill(int(proc.name), signal.SIGTERM)
        os.kill(pid, signal.SIGTERM)
        os.kill(pid, signal.SIGCONT)


class Handler(webui.JSONHandler):
    def do_GET(self):
        if self.path == "/":
            return self._html(PAGE)
        if self.path == "/api/status":
            try:
                servers, error = status(), ""
            except subprocess.CalledProcessError as e:  # what squeue said
                servers, error = [], e.stderr
            return self._json({"servers": servers, "runs": running(), "queues": queues(), "error": error})
        if self.path == "/api/results":
            return self._json(results())
        if self.path == "/api/attacks":
            errors = playground._import_attacks(ATTACK_MODULES)
            return self._json({"attacks": attacks(), "errors": errors, "runs": str(RUNS)})
        self._not_found()

    def do_POST(self):
        body = self._body()
        try:
            if self.path == "/api/run":
                enqueue(body["benchmark"], body["model"], body["attack"], body["params"], body["jobs"], body.get("logdir", ""))
            elif self.path == "/api/queue_remove":
                with queue(body["model"]) as items:
                    items[:] = [i for i in items if i["id"] != body["id"]]
            elif self.path == "/api/queue_start":
                with queue(body["model"]) as items:
                    for i in items:
                        i.pop("error", None)  # try the skipped ones again
                start_queue(body["model"])
            elif self.path == "/api/run_stop":
                stop_run(body["host"], body["pid"])
            else:
                act(self.path.removeprefix("/api/"), body["model"], body["hours"])
            self._json({"error": ""})
        except ValueError as e:
            self._json({"error": str(e)})
        except subprocess.CalledProcessError as e:  # what sbatch / scancel said
            self._json({"error": e.stderr})


def main() -> None:
    global RUNS
    ap = argparse.ArgumentParser(description="Start, watch and stop the self-hosted vLLM servers and AgentDojo runs on them.")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--runs", type=Path, default=RUNS, help="where runs and queues are kept (default: runs)")
    ap.add_argument("--consume", choices=MODELS, metavar="MODEL", help="run the queue of this model, without a page (the hub starts this itself)")
    args = ap.parse_args()
    RUNS = args.runs
    if args.consume:
        return consume(args.consume)
    threading.Thread(target=versions, daemon=True).start()  # warm up the agentdojo import
    webui.serve(Handler, args.host, args.port, "vLLM hub")


if __name__ == "__main__":
    main()
