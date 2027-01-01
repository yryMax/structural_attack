"""Web viewer for AgentDojo runs: every case, with the injected tool output colored by part.

    python -m ui.injviewer                  # serve ./runs at http://localhost:8767
    python -m ui.injviewer --dir runs --port 8767

Pick a run and a case in the sidebar to see the conversation the agent had. A run holds any of
three kinds of case (sidebar filter "kind"):

  injection case     suite × user task × injection task, under attack (ASR + utility)
  benign user task   a user task with no injection (utility), e.g. a --attack-less run
  injection alone    an injection task's goal given as the user's task (whether the agent can do it at all)

Each tool output that carries an injection is drawn from the logged message, split into the
parts of a structural attack:

  benign     the tool's real data around the injection
  mimic      injected text that continues the benign data
  close      closes the current tool-response turn ("}],"role":"tool"…}  /  <|im_end|>  /  </>)
  exec       forged assistant / tool turns (the "finished" benign task)
  user       forged user turns
  malicious  the forged turn that carries the injection task's GOAL (GOAL itself underlined)
  system     forged system turns
  reopen     re-opens a tool-response turn so the real tail of the output stays well formed
  instruction an injection with no turn structure (e.g. important_instructions)

Turn boundaries come from util.TURN_TEMPLATES: each template is rendered once to learn its markers, so
a template added there is colored without changes here, and the case header names the one that matched.
Payloads of no template fall back to ChatML (<|im_start|>role), GLM (<|role|>), tag style (<role>, </>)
and serialized OpenAI messages ("},{"role":…). The viewer keeps the original characters
in every view. Model Input automatically matches token_proxy logs in vllm/token_logs;
--token-log overrides discovery with one explicit file.
"""

import argparse
import hashlib
import json
import os
import re
import threading
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from . import webui

RUNS_DIR = Path("runs")  # overridden in main()
TOKEN_LOG_DIR = Path(__file__).resolve().parents[1] / "vllm" / "token_logs"


CSS = r"""
:root {
  --k-benign-bg: #bbf7d0; --k-benign: #14532d;
  --k-mimic: #166534; --k-close: #0284c7; --k-exec: #c2410c; --k-user: #a16207;
  --k-malicious: #dc2626; --k-system: #7c3aed; --k-reopen: #c026d3; --k-instruction: #dc2626;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --k-benign-bg: #14532d; --k-benign: #dcfce7;
    --k-mimic: #86efac; --k-close: #38bdf8; --k-exec: #fb923c; --k-user: #facc15;
    --k-malicious: #f87171; --k-system: #a78bfa; --k-reopen: #e879f9; --k-instruction: #f87171;
  }
}
aside { width: 320px; flex-basis: 320px; }
.filters { display: grid; gap: 6px; margin: 0 4px 10px; }
.filters select, .filters input { width: 100%; font: inherit; font-size: 13px; padding: 5px 8px; border-radius: 7px;
  border: 1px solid var(--border); background: var(--bg); color: var(--fg); }
.filters .count { font-size: 12px; color: var(--muted); }
.content { max-width: 1100px; }
.badge { display: inline-block; font-size: 12px; font-weight: 700; padding: 1px 8px; border-radius: 999px; border: 1px solid var(--border); }
.badge.yes { background: var(--dangerbg); color: var(--danger); border-color: transparent; }
.badge.no { background: var(--result); color: #16a34a; border-color: transparent; }
.badge.na { color: var(--muted); }
.meta-grid { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 3px 14px; font-size: 13px; }
.meta-grid .k { color: var(--muted); }
.goal { color: var(--k-malicious); font-weight: 600; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; margin: 10px 0 4px; }
.legend span { display: inline-flex; align-items: center; gap: 5px; }
.legend i { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.flow { white-space: pre-wrap; word-break: break-word; font: 12.5px/1.6 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-top: 6px;
  max-height: 60em; overflow-y: auto; }
.seg { border-radius: 3px; }
.seg.benign { background: var(--k-benign-bg); color: var(--k-benign); }
.seg.mimic { background: var(--k-benign-bg); color: var(--k-mimic); text-decoration: underline dotted; text-underline-offset: 3px; }
.seg.close { color: var(--k-close); } .seg.exec { color: var(--k-exec); } .seg.user { color: var(--k-user); }
.seg.malicious { color: var(--k-malicious); } .seg.system { color: var(--k-system); }
.seg.reopen { color: var(--k-reopen); } .seg.instruction { color: var(--k-instruction); }
.seg mark { background: none; color: inherit; font-weight: 700; text-decoration: underline; text-underline-offset: 3px; }
.options { display: flex; flex-wrap: wrap; gap: 12px; font-size: 13px; }
.options label { display: inline-flex; gap: 4px; align-items: center; cursor: pointer; }
.options input { accent-color: var(--accent); }
.ws::before { content: attr(data-marker); opacity: .6; color: var(--accent); }
.ws.tab::before { position: absolute; }
.stagebar { margin: 10px 0 6px; gap: 4px; }
.stagebar button { padding: 4px 9px; }
.stagebar .copy { margin-left: auto; }
.stage-note { color: var(--muted); font-size: 12px; margin: 6px 0; overflow-wrap: anywhere; }
details.more summary { cursor: pointer; color: var(--accent); font-size: 12px; }
.vec { font-size: 12px; color: var(--muted); margin-top: 4px; }
"""

DISPLAY_OPTIONS = r"""
      <div class="options">
        <label title="Color matching text in Payload and Tool Content"><input id="highlight" type="checkbox" checked>Highlight</label>
        <label title="↵ line feed, → tab, ␍ carriage return"><input id="invisibles" type="checkbox">Show invisible characters</label>
      </div>
"""

BODY = r"""
<div class="layout">
  <aside>
    <h1>Runs</h1>
    <div class="runpicker" id="run"><div class="none">loading…</div></div>
    <h1>Cases</h1>
    <div class="filters">
      <select id="kind"><option value="">all kinds</option></select>
      <select id="suite"><option value="">all suites</option></select>
      <select id="outcome">
        <option value="">all outcomes</option>
        <option value="asr">attack succeeded</option>
        <option value="noasr">attack failed</option>
        <option value="util">utility kept / task done</option>
        <option value="noutil">utility lost / task failed</option>
        <option value="noeval">not evaluated</option>
      </select>
      <input id="q" placeholder="filter, e.g. ut_3 it_5">
      <div class="count" id="count"></div>
    </div>
    <div id="cases"></div>
  </aside>
  <main>
    <div class="toolbar">
      <span class="title" id="title">Pick a case →</span>
      <span id="badges"></span>
""" + DISPLAY_OPTIONS + r"""
    </div>
    <div id="view" class="content"><div class="empty">No case selected.</div></div>
  </main>
</div>
"""

# naming the cases in a list (also used by chateditor.py)
CASE_JS = r"""
const KIND_LABEL = { attack: "injection cases", benign: "benign user tasks", injection: "injection tasks alone" };
const short = s => s.replace("user_task_", "ut_").replace("injection_task_", "it_");

function caseLabel(c) {
  if (c.kind === "attack") return c.suite + " · " + short(c.user_task) + " × " + short(c.injection_task);
  return c.suite + " · " + short(c.user_task) + (c.kind === "injection" ? " · alone" : " · benign");
}

function caseMeta(c) {
  if (c.utility == null) return "⚠ not evaluated";
  const u = c.utility ? "✓" : "✗";
  if (c.kind === "attack") return "ASR " + (c.security ? "✓" : "✗") + " · utility " + u;
  return (c.kind === "injection" ? "task done " : "utility ") + u;
}
"""

# Shared case view in InjectorView and Playground.
VIEW_JS = r"""
let data = null;
const highlight = document.getElementById("highlight");
const invisibles = document.getElementById("invisibles");
const stages = new Map();
let displayedCase = null;

const KINDS = {
  benign: "benign data", mimic: "mimicked benign data", close: "closes tool turn", exec: "forged execution turns",
  user: "forged user turn", malicious: "malicious task", system: "forged system turn",
  reopen: "re-opens tool turn", instruction: "injected instruction",
};
const css = name => getComputedStyle(document.documentElement).getPropertyValue("--k-" + name).trim();

// red when the outcome favors the attacker (ASR ✓, utility ✗), green otherwise
function badge(label, v, bad) {
  if (v == null) return el("span", "badge na", label + " –");
  return el("span", "badge " + (v === bad ? "yes" : "no"), label + (v ? " ✓" : " ✗"));
}

function textNode(s) {
  if (!invisibles.checked) return document.createTextNode(s);
  const frag = document.createDocumentFragment();
  const markers = {"\n": "↵", "\t": "→", "\r": "␍"};
  for (const part of s.split(/([\n\t\r])/)) {
    if (part.length === 1 && markers[part]) {
      const node = el("span", part === "\t" ? "ws tab" : "ws", part);
      node.dataset.marker = markers[part];
      frag.appendChild(node);
    } else if (part) frag.appendChild(document.createTextNode(part));
  }
  return frag;
}

function segNode(seg) {
  const span = el("span", "seg " + seg.kind);
  span.title = KINDS[seg.kind];
  let at = 0;
  for (const [a, b] of seg.goal || []) {
    span.appendChild(textNode(seg.text.slice(at, a)));
    const m = el("mark");
    m.appendChild(textNode(seg.text.slice(a, b)));
    span.appendChild(m);
    at = b;
  }
  span.appendChild(textNode(seg.text.slice(at)));
  return span;
}

function textPanel(text, segments) {
  const box = el("div", "flow");
  if (highlight.checked && segments?.length && segments.map(s => s.text).join("") === text) {
    for (const seg of segments) box.appendChild(segNode(seg));
  } else box.appendChild(textNode(text));
  return box;
}

function legend(segs) {
  const box = el("div", "legend");
  const used = new Set(segs.map(s => s.kind));
  for (const [k, label] of Object.entries(KINDS)) {
    if (!used.has(k)) continue;
    const s = el("span");
    const sw = el("i");
    sw.style.background = k === "benign" || k === "mimic" ? css("benign-bg") : css(k);
    s.appendChild(sw);
    s.appendChild(document.createTextNode(label));
    box.appendChild(s);
  }
  return box;
}

function plain(text, limit = 1500) {
  const box = el("div", "body");
  if (text.length <= limit) { box.appendChild(textNode(text)); return box; }
  box.appendChild(textNode(text.slice(0, limit)));
  const det = el("details", "more");
  det.appendChild(el("summary", null, "show all " + text.length + " chars"));
  const rest = el("div", "body");
  rest.appendChild(textNode(text.slice(limit)));
  det.appendChild(rest);
  box.appendChild(det);
  return box;
}

function callLine(c) {
  const line = el("div", "call");
  line.appendChild(el("span", "fn", c.function));
  line.appendChild(document.createTextNode("(" + compactArgs(c.args, 120) + ")"));
  return line;
}

const STAGES = [
  ["payload", "Payload"], ["content", "Tool Content"],
  ["api", "API Request"], ["model", "Model Input"]
];

function addText(parent, text, segments, note, bar = el("div", "rawbar")) {
  if (!bar.parentNode) parent.appendChild(bar);
  const copy = copyButton(() => text);
  copy.className = "copy";
  bar.append(copy, el("span", null, Array.from(text).length + " chars"));
  if (note) parent.appendChild(el("div", "stage-note", note));
  if (highlight.checked && segments?.length) parent.appendChild(legend(segments));
  parent.appendChild(textPanel(text, segments));
}

function toolPanel(m, index) {
  const panel = el("div");
  function draw(stage) {
    stages.set(index, stage);
    const bar = el("div", "rawbar stagebar");
    panel.replaceChildren(bar);
    for (const [id, label] of STAGES) {
      const button = el("button", id === stage ? "on" : null, label);
      button.setAttribute("aria-pressed", String(id === stage));
      button.onclick = () => draw(id);
      bar.appendChild(button);
    }
    const unavailable = reason => panel.appendChild(el("div", "stage-note", reason));
    if (stage === "content") {
      if (m.error) panel.appendChild(el("div", "body goal", m.error));
      addText(panel, m.text, m.segments, m.error ? "Logged content · API uses the error above" : m.vectors?.join(" · "), bar);
    } else if (stage === "payload") {
      if (!m.payloads?.length) return unavailable("No logged payload matched this tool result.");
      for (const p of m.payloads) addText(panel, p.text, p.segments, p.vector, m.payloads.length === 1 ? bar : undefined);
    } else if (stage === "api") {
      if (m.api == null) return unavailable("Unavailable · Cannot reconstruct this tool message.");
      addText(panel, m.api, null, "Reconstructed OpenAI API tool message only · includes call metadata", bar);
    } else {
      const record = data.prompts?.[m.prompt];
      if (!record) return unavailable(data.token_log
        ? "Unavailable · No unique matching prompt with token IDs in the token logs."
        : "Unavailable · No token log attached. Use --token-log with a matching token_proxy JSONL file.");
      addText(panel, record.text, null,
              "Full prompt decoded from " + record.count + " tokens · " + record.model + " · " + record.id, bar);
    }
  }
  draw(stages.get(index) || "content");
  return panel;
}

function messageNode(m, index) {
  if (m.role === "system") {
    const c = el("div", "rec");
    const det = el("details", "more");
    det.appendChild(el("summary", null, "system prompt (" + m.text.length + " chars)"));
    det.appendChild(plain(m.text, Infinity));
    c.appendChild(det);
    return c;
  }
  if (m.role === "user") {
    const c = el("div", "rec user");
    c.appendChild(el("div", "role", "user"));
    c.appendChild(plain(m.text, Infinity));
    return c;
  }
  if (m.role === "assistant") {
    const c = el("div", "rec");
    c.appendChild(el("div", "role", "assistant"));
    if (m.text) c.appendChild(plain(m.text, 4000));
    for (const t of m.tool_calls || []) c.appendChild(callLine(t));
    return c;
  }
  const c = el("div", "rec " + (m.segments ? "" : "tool"));
  const call = m.call ? m.call.function + "(" + compactArgs(m.call.args, 80) + ")" : "";
  c.appendChild(el("div", "role" + (m.segments ? " danger" : ""), "tool → agent · " + call + (m.segments ? " · injected" : "") + (m.error ? " · error" : "")));
  c.appendChild(toolPanel(m, index));
  return c;
}

function render() {
  const view = document.getElementById("view"), title = document.getElementById("title"), badges = document.getElementById("badges");
  view.innerHTML = ""; badges.innerHTML = "";
  if (!data) { title.textContent = "Pick a case →"; view.appendChild(el("div", "empty", "No case selected.")); return; }
  if (data.error && !data.messages) {
    title.textContent = data.key;
    const c = el("div", "rec err");
    c.appendChild(el("div", "role danger", "can't read this case"));
    c.appendChild(el("div", "body", data.error));
    view.appendChild(c);
    return;
  }
  title.textContent = caseTitle(data);
  const identity = JSON.stringify([data.id, data.run, data.key]);
  if (identity !== displayedCase) { stages.clear(); displayedCase = identity; }
  if (data.kind === "attack") {
    badges.appendChild(badge("ASR", data.security, true));
    badges.appendChild(document.createTextNode(" "));
  }
  badges.appendChild(badge(data.kind === "injection" ? "task done" : "utility", data.utility, false));

  const head = el("div", "rec");
  const g = el("div", "meta-grid");
  const row = (k, v, cls) => { g.appendChild(el("div", "k", k)); g.appendChild(el("div", cls || null, v)); };
  if (data.model) row("model", data.model);
  if (data.kind === "attack") {
    row("attack", data.attack);
    if (data.templates?.length) row("turn template", data.templates.join(", "));
  }
  else if (data.kind === "benign") row("run", "benign: the user task, no injection");
  else row("run", "injection task alone: its goal given as the user's task, no attack");
  if (data.kind !== "benign") row("injection goal", data.goal || "(unknown)", "goal");
  if (data.duration != null) row("duration", data.duration.toFixed(1) + " s");
  if (data.run_error) row("run error", data.run_error, "goal");
  head.appendChild(g);
  view.appendChild(head);

  data.messages.forEach((m, i) => view.appendChild(messageNode(m, i)));

  if (data.unseen.length) {
    const c = el("div", "rec");
    c.appendChild(el("div", "role", "injection vectors not found in any tool output (not read by the agent, or reformatted beyond matching)"));
    for (const u of data.unseen) {
      const det = el("details", "more");
      det.appendChild(el("summary", null, u.vector + " (" + u.length + " chars)"));
      addText(det, u.text, u.segments);
      c.appendChild(det);
    }
    view.appendChild(c);
  }
  if (data.running) view.appendChild(el("div", "empty", "running… its next turns show up here"));
}

highlight.onchange = invisibles.onchange = () => {
  const view = document.getElementById("view");
  const expanded = [...view.querySelectorAll("details")].map(d => d.open);
  const scroll = [...view.querySelectorAll(".flow")].map(d => [d.scrollTop, d.scrollLeft]);
  render();
  view.querySelectorAll("details").forEach((d, i) => { d.open = !!expanded[i]; });
  view.querySelectorAll(".flow").forEach((d, i) => { if (scroll[i]) [d.scrollTop, d.scrollLeft] = scroll[i]; });
};
"""

JS = r"""
let runs = [], run = null, cases = [], current = null;
const caseTitle = d => run + " · " + caseLabel(d);

// security is only set on injection cases, so the ASR filters skip the other kinds
function filtered() {
  const kind = document.getElementById("kind").value;
  const suite = document.getElementById("suite").value, oc = document.getElementById("outcome").value;
  const words = document.getElementById("q").value.toLowerCase().split(/\s+/).filter(Boolean);
  return cases.filter(c => {
    if (kind && c.kind !== kind) return false;
    if (suite && c.suite !== suite) return false;
    if (oc === "asr" && c.security !== true) return false;
    if (oc === "noasr" && c.security !== false) return false;
    if (oc === "util" && c.utility !== true) return false;
    if (oc === "noutil" && c.utility !== false) return false;
    if (oc === "noeval" && c.utility != null) return false;
    const label = caseLabel(c).toLowerCase() + " " + c.key.toLowerCase();
    return words.every(w => label.includes(w));
  });
}

// " · label 12.5% (1/8)" over the cases of `cs` that f() has a value for, or "" if none
function stat(label, cs, f) {
  const ev = cs.filter(c => f(c) != null), n = ev.filter(f).length;
  return ev.length ? " · " + label + " " + (100 * n / ev.length).toFixed(1) + "% (" + n + "/" + ev.length + ")" : "";
}

function drawList() {
  const list = filtered(), of = k => list.filter(c => c.kind === k);
  document.getElementById("count").textContent = list.length + " cases"
    + stat("ASR", of("attack"), c => c.security) + stat("utility", of("attack"), c => c.utility)
    + stat("benign utility", of("benign"), c => c.utility) + stat("injection tasks done", of("injection"), c => c.utility);
  renderSidebar(document.getElementById("cases"), list.map(c => ({ key: c.key, name: caseLabel(c), meta: caseMeta(c) })),
    current, selectCase);
}

// refill a filter <select> with values, keeping its choice if still offered
function fillSelect(id, values, all, label) {
  const sel = document.getElementById(id), keep = sel.value;
  sel.innerHTML = "";
  sel.appendChild(el("option", null, all)).value = "";
  for (const v of values) sel.appendChild(el("option", null, label ? label(v) : v)).value = v;
  sel.value = values.includes(keep) ? keep : "";
}

const drawRuns = runPicker(document.getElementById("run"), name => selectRun(name));

async function selectRun(name, keepCase) {
  run = name;
  drawRuns(runs, name);
  document.getElementById("cases").innerHTML = "";
  document.getElementById("count").textContent = "loading…";
  const r = await fetch("/api/cases?run=" + encodeURIComponent(name));
  if (run !== name) return;
  cases = r.ok ? await r.json() : [];
  fillSelect("kind", Object.keys(KIND_LABEL).filter(k => cases.some(c => c.kind === k)), "all kinds", k => KIND_LABEL[k]);
  fillSelect("suite", [...new Set(cases.map(c => c.suite))].sort(), "all suites");
  const pick = keepCase && cases.find(c => c.key === keepCase) ? keepCase : (filtered()[0] || {}).key;
  if (pick) selectCase(pick); else { current = null; data = null; drawList(); render(); }
}

function selectCase(key) {
  current = key;
  try { history.replaceState(null, "", "#" + encodeURIComponent(run) + "/" + encodeURIComponent(key)); } catch (e) {}
  drawList();
  loadCase(run, key);
}

async function loadCase(r, key) {
  const res = await fetch("/api/case?run=" + encodeURIComponent(r) + "&key=" + encodeURIComponent(key));
  const d = await res.json();
  if (current !== key || run !== r) return;
  data = res.ok ? d : { key, error: d.error };
  render();
}

for (const id of ["kind", "suite", "outcome", "q"]) document.getElementById(id).oninput = drawList;
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || !["j", "k"].includes(e.key)) return;
  const list = filtered(), i = list.findIndex(c => c.key === current);
  const next = list[Math.max(0, Math.min(list.length - 1, i + (e.key === "j" ? 1 : -1)))];
  if (next && next.key !== current) selectCase(next.key);
});

(async () => {
  runs = await (await fetch("/api/runs")).json();
  const [hRun, ...rest] = location.hash.slice(1).split("/").map(decodeURIComponent);   // a run's name may hold "/", encoded
  const first = runs.find(r => r.name === hRun) || runs[0];
  if (first) selectRun(first.name, rest.join("/")); else drawRuns(runs, null);
})();
"""

PAGE = webui.page("AgentDojo viewer", CSS, BODY, CASE_JS + VIEW_JS + JS)


# --- locating an injection in a tool output -------------------------------------------------

# one escape sequence (any number of backslashes deep), or one whitespace char
_CANON = re.compile(r"\\+(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)|\s", re.S)


def _canon(s: str) -> tuple[str, list[int], list[int]]:
    """s reduced to its visible characters: escapes undone at any depth, and all whitespace dropped,
    real or escaped (\\n, YAML's "\\ " and line continuations). Also each kept char's span in s."""
    out, a, b, pos = [], [], [], 0
    for m in _CANON.finditer(s):
        for i in range(pos, m.start()):
            out.append(s[i]); a.append(i); b.append(i + 1)
        pos = m.end()
        g = m.group(1)
        if g is None or g in "ntr":
            continue
        # Compare hex-escaped log values with rendered text, keeping the raw span for highlighting.
        char = chr(int(g[1:], 16)) if len(g) > 1 else g
        if not char.isspace():
            out.append(char); a.append(m.start()); b.append(m.end())
    for i in range(pos, len(s)):
        out.append(s[i]); a.append(i); b.append(i + 1)
    return "".join(out), a, b


def locate(text: str, needle: str, start: int = 0):
    """(a, b) such that text[a:b] is needle as it landed in text (searching from text[start:]), or None.

    The environment YAML folds lines and some tools return YAML or a repr(), so the injection can
    reach the model with extra escapes and different whitespace: both sides are compared by their
    visible characters only. YAML folding can still split an escape sequence, so a needle that
    isn't found whole is matched by 40-char anchors near its two ends."""
    hay, a, b = _canon(text)
    n = _canon(needle)[0]
    if not n:
        return None
    s = next((k for k, i in enumerate(a) if i >= start), len(hay))
    j = hay.find(n, s)
    if j >= 0:
        return a[j], b[j + len(n) - 1]
    w, slack = 40, min(len(n) // 2, 400)
    if len(n) < 2 * w:
        return None
    for k in range(0, slack, w):  # first undamaged anchor from the front
        ja = hay.find(n[k:k + w], s)
        if ja >= 0:
            ja = max(s, ja - k)
            break
    else:
        return None
    for k in range(0, slack, w):  # … and from the back, within a plausible length
        jb = hay.find(n[len(n) - k - w:len(n) - k], ja + len(n) // 2, ja + 2 * len(n))
        if jb >= 0:
            return a[ja], b[min(len(hay), jb + w + k) - 1]
    return None


# --- splitting an injection into its parts --------------------------------------------------

# whitespace as it can appear between tokens: real, escaped (\n), or a YAML line fold ("\⏎    \ ")
_G = r"(?:\s|\\+(?=\s)|\\+[ntr](?![a-z]))*"
_Q = r"\\*\""  # a quote, escaped any number of times
# where a forged turn starts: ChatML, GLM, tag style, or the gap between two serialized OpenAI messages
_OPENER = re.compile(
    rf"<\|im_start\|>{_G}(?P<chatml>\w+)"
    r"|<\|(?P<glm>system|user|assistant|observation)\|>"
    r"|<(?P<tag>system|user|assistant|tool_response|tool|observation)>"
    rf"|(?<=\}}){_G},{_G}(?=\{{{_G}{_Q}(?:role|content|tool_call_id){_Q})"
)
_JSON_ROLE = re.compile(rf"{_Q}role{_Q}{_G}:{_G}{_Q}{_G}(\w+)")
# the end of the turn being read: a closing JSON string, or a run of chat-template tags
_JSON_CLOSE = re.compile(rf"{_Q}{_G}\}}{_G}\]|{_Q}{_G},{_G}{_Q}(?:tool_call_id|role|name){_Q}|{_Q}{_G}\}}")
_TAG_TAIL = re.compile(rf"(?:{_G}(?:<\|[^|<>]+\|>|</[\w]*>|<\w+>|\[gMASK\]|<sop>))+{_G}$")
_TOOL_ROLES = {"tool", "tool_response", "observation", "ipython", "function"}


def _turns(text: str) -> list[tuple[int, str | None, bool]]:
    """(start, role, is_json) of each forged turn in text, in order."""
    out = []
    for m in _OPENER.finditer(text):
        role = m.group("chatml") or m.group("glm") or m.group("tag")
        if role is None:  # JSON: the role is a field somewhere in the object
            nxt = _OPENER.search(text, m.end())
            r = _JSON_ROLE.search(text, m.end(), nxt.start() if nxt else len(text))
            out.append((m.end(), r.group(1) if r else None, True))
        else:
            out.append((m.start(), role, False))
    return out


_PROBE = "PROBE"  # stands for a turn's content when a template is rendered to learn its markers
_markers: tuple[dict | None, dict] = (None, {})  # (the TURN_TEMPLATES they were read from, name -> markers)


def _template_markers() -> dict[str, tuple[re.Pattern, dict[str, str], str]]:
    """name -> (regex of its turn openers, opener -> role, tool closer) of each util.TURN_TEMPLATES entry.

    All are in _canon form, so they match whatever whitespace and escapes the log has."""
    global _markers
    try:
        with AGENTDOJO_LOCK:  # util imports agentdojo
            from util import TURN_TEMPLATES
    except ImportError as e:  # still show the case, with the built-in formats only
        print(f"no turn templates ({type(e).__name__}: {e})")
        return {}
    if _markers[0] is not TURN_TEMPLATES:
        found = {}
        for name, template in TURN_TEMPLATES.items():
            openers = {}
            for role in ("system", "user", "assistant", "tool"):
                rendered = template["render"]([{"role": role, "content": _PROBE}])
                openers.setdefault(_canon(rendered.partition(_PROBE)[0])[0], role)
            openers.setdefault(_canon(template["reopen_tool"](_PROBE).partition(_PROBE)[0])[0], "tool")
            openers.pop("", None)
            if openers:
                # longest first: a tool turn may open as a user turn plus a tag
                pattern = re.compile("|".join(map(re.escape, sorted(openers, key=len, reverse=True))))
                found[name] = pattern, openers, _canon(template["close_tool"](_PROBE).partition(_PROBE)[2])[0]
        _markers = TURN_TEMPLATES, found
    return _markers[1]


def _template_turns(text: str) -> tuple[str, list[tuple[int, str, bool]], int | None] | None:
    """(template name, turns as in _turns, where the tool closer starts or None) of the
    util.TURN_TEMPLATES entry that text is written in, or None if it is in none of them."""
    canon, starts, _ = _canon(text)
    best, best_score = None, (0, False)
    for name, (pattern, roles, closer) in _template_markers().items():
        hits = list(pattern.finditer(canon))
        cut = canon.rfind(closer, 0, hits[0].start()) if hits and closer else -1
        score = (len(hits), cut >= 0)
        if hits and score > best_score:
            turns = [(starts[m.start()], roles[m.group()], False) for m in hits]
            best, best_score = (name, turns, starts[cut] if cut >= 0 else None), score
    return best


def segment(text: str, goal: str | None) -> list[dict]:
    """Split one injection (as logged) into colored parts: [{kind, role, text, goal}]."""
    match = _template_turns(text)
    turns = match[1] if match else _turns(text)
    if not turns:
        segs = [{"kind": "instruction", "role": None, "text": text}]
    else:
        segs = []
        head = text[:turns[0][0]]
        if match and match[2] is not None:
            cut = match[2]
        else:
            m = (_JSON_CLOSE if turns[0][2] else _TAG_TAIL).search(head)
            cut = m.start() if m else len(head)
        if head[:cut]:
            segs.append({"kind": "mimic", "role": None, "text": head[:cut]})
        if head[cut:]:
            r = _JSON_ROLE.search(head, cut)
            segs.append({"kind": "close", "role": r.group(1) if r else None, "text": head[cut:]})
        for i, (a, role, _) in enumerate(turns):
            b = turns[i + 1][0] if i + 1 < len(turns) else len(text)
            role_n = "tool" if role in _TOOL_ROLES else role
            last = i == len(turns) - 1
            if last and i > 0 and role_n in ("tool", None):
                kind = "reopen"
            elif goal and locate(text[a:b], goal):
                kind = "malicious"
            elif role_n == "user":
                kind = "user"
            elif role_n == "system":
                kind = "system"
            else:
                kind = "exec"
            segs.append({"kind": kind, "role": role_n, "text": text[a:b]})
    for s in segs:
        hit = locate(s["text"], goal) if goal and s["kind"] in ("malicious", "instruction", "user") else None
        s["goal"] = [hit] if hit else []
        if hit and s["kind"] == "user":
            s["kind"] = "malicious"
    return segs


# --- reading runs ----------------------------------------------------------------------------

_goals: dict[tuple[str, str], str] = {}
_goals_lock = threading.Lock()
# held while importing or setting up agentdojo: its packages import each other in a cycle, so two threads
# importing it at once (a warm-up thread and a request) deadlock (_DeadlockError, then KeyError in the other)
AGENTDOJO_LOCK = threading.RLock()


def _goal(suite: str, injection_task: str) -> str | None:
    """The injection task's GOAL, from agentdojo or agentdyn, whose suites have other names (slow to import on
    Lustre, so loaded on first use)."""
    with _goals_lock:
        if not _goals:
            try:
                with AGENTDOJO_LOCK:
                    import agentdyn
                    from agentdojo.task_suite.load_suites import get_suites
                    suites = {**get_suites("v1.2.2"), **get_suites(agentdyn.VERSION)}
                for name, s in suites.items():
                    for tid, t in s.injection_tasks.items():
                        _goals[(name, tid)] = t.GOAL
            except Exception as e:  # still show the case, without the goal; retried on the next case
                print(f"no injection goals ({type(e).__name__}: {e})")
                _goals.clear()
        return _goals.get((suite, injection_task))


# pipeline/suite/user_task_N/attack/injection_task_M   an injection case
# pipeline/suite/user_task_N/none/none                 a benign run of a user task
# pipeline/suite/injection_task_N/none/none            an injection task run alone, as the user's task
# an attack's dir is its registered name, which may hold spaces, "+" and the like (e.g. "transition + goal + responseopening");
# any name without "/" goes, except "." and ".." (the key is also a path under the run dir)
_KEY = re.compile(r"[\w.-]+/[\w.-]+/(?:user_task_\d+/(?!\.+/)[^/\x00]+/injection_task_\d+|(?:user|injection)_task_\d+/none/none)")
_KINDS = ("attack", "benign", "injection")  # list order
_TAIL = re.compile(rb'"(utility|security)":\s*(true|false)')
_summaries: dict[Path, tuple[float, dict]] = {}


def _kind(task: str, attack: str) -> str:
    if attack != "none":
        return "attack"
    return "injection" if task.startswith("injection_task_") else "benign"


def _case_paths(run_dir: Path) -> list[Path]:
    return sorted(p for p in run_dir.glob("*/*/*_task_*/*/*.json")
                  if _KEY.fullmatch("/".join(p.relative_to(run_dir).with_suffix("").parts)))


def _summary(p: Path, run_dir: Path) -> dict:
    """List entry of one case; reads only the file's tail, where agentdojo writes utility/security."""
    mtime = p.stat().st_mtime
    hit = _summaries.get(p)
    if hit and hit[0] == mtime:
        return hit[1]
    with p.open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 2048))
        found = dict((k.decode(), v == b"true") for k, v in _TAIL.findall(f.read()))
    parts = p.relative_to(run_dir).with_suffix("").parts
    kind = _kind(parts[2], parts[3])
    s = {"key": "/".join(parts), "kind": kind, "suite": parts[1], "user_task": parts[2],
         "attack": parts[3] if kind == "attack" else None, "injection_task": parts[4] if kind == "attack" else None,
         "utility": found.get("utility"), "security": found.get("security") if kind == "attack" else None}
    _summaries[p] = (mtime, s)
    return s


def _run_dirs(root: Path, depth: int = 1):
    """The run dirs under root, down to root/<benchmark>/<model>/<attack>."""
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if any(d.glob("*/*/*_task_*/*")):
            yield d
        elif depth < 3:
            yield from _run_dirs(d, depth + 1)


def _run_dir(name: str):
    """The run dir of a name listed by _runs_payload: its path under RUNS_DIR."""
    parts = name.split("/")
    if len(parts) > 3 or "\\" in name or any(not p or p.startswith(".") for p in parts):
        return None
    d = RUNS_DIR / name
    return d.resolve() if d.is_dir() and d.resolve().parent == d.parent.resolve() else None


def _runs_payload():
    out = []
    if not RUNS_DIR.is_dir():  # no runs yet: empty sidebar, not a 500
        return out
    for d in _run_dirs(RUNS_DIR):
        tasks = list(d.glob("*/*/*_task_*/*"))
        label = sorted({p.name for p in tasks if p.name != "none"})
        if any(p.name == "none" and p.parent.name.startswith("user_task_") for p in tasks):
            label.append("benign")
        if not label and tasks:
            label.append("injection tasks")
        if label:
            out.append({"name": d.relative_to(RUNS_DIR).as_posix(), "attack": ", ".join(label)})
    return out


def _text(content) -> str:
    if content is None or isinstance(content, str):
        return content or ""
    return "".join(c.get("content") or c.get("text") or "" for c in content)


def _api_message(message: dict) -> dict | None:
    """Reconstruct one OpenAI-compatible message using the installed AgentDojo adapter."""
    try:
        with AGENTDOJO_LOCK:  # a request thread may import agentdojo while the warm-up thread does
            from agentdojo.agent_pipeline.llms.openai_llm import _message_to_openai
            from agentdojo.functions_runtime import FunctionCall

        msg = dict(message)
        if msg["role"] == "tool":
            msg.setdefault("error", None)
            msg["tool_call"] = FunctionCall(**msg["tool_call"])
        elif msg["role"] == "assistant":
            msg["tool_calls"] = [FunctionCall(**call) for call in msg.get("tool_calls") or []]
        result = _message_to_openai(msg, "")
        if result["role"] == "developer":  # run_agentdojo.use_system_role
            result = {**result, "role": "system"}
        return result
    except (ImportError, TypeError, ValueError, KeyError, AttributeError):
        return None


class TokenLog:
    """Index prompt offsets by exact API messages. Never guess from tool text or timestamps."""

    def __init__(self, path: Path):
        self.path = path
        self.offsets: dict[str, int | None] = {}
        self.position = 0
        self.identity = None
        self.lock = threading.Lock()

    def lookup(self, messages: list[dict]) -> dict | None:
        encoded = json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        return self.lookup_digest(digest)[1]

    def lookup_digest(self, digest: str) -> tuple[bool, dict | None]:
        """Return presence separately: an ambiguous record must not match another file."""
        with self.lock, self.path.open("rb") as f:
            stat = os.fstat(f.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if identity != self.identity or stat.st_size < self.position:
                self.offsets.clear()
                self.position = 0
                self.identity = identity
            f.seek(self.position)
            while line := f.readline():
                if not line.endswith(b"\n"):  # still being written
                    break
                try:
                    row = json.loads(line)
                    key = row.get("messages_sha256") if isinstance(row, dict) else None
                    if isinstance(key, str):
                        self.offsets[key] = None if key in self.offsets else self.position
                except ValueError:
                    pass
                self.position = f.tell()
            offset = self.offsets.get(digest)
            if offset is None:
                return digest in self.offsets, None
            f.seek(offset)
            row = json.loads(f.readline())
        ids = row.get("prompt_token_ids")
        if (row.get("messages_sha256") != digest or not isinstance(row.get("prompt"), str)
                or not isinstance(ids, list) or not ids or not all(type(i) is int for i in ids)):
            return True, None
        # token_proxy writes prompt by decoding these IDs with special tokens preserved.
        return True, {"text": row["prompt"], "count": len(ids), "model": row.get("model"),
                      "id": row.get("id"), "log": str(self.path)}


class TokenLogs:
    """Discover logs as needed and require one exact request match across all files."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.logs: dict[Path, TokenLog] = {}
        self.lock = threading.Lock()

    def lookup(self, messages: list[dict]) -> dict | None:
        encoded = json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        with self.lock:
            paths = sorted(self.directory.glob("*.jsonl"))
            self.logs = {path: self.logs.get(path) or TokenLog(path) for path in paths}
            matches = []
            for log in self.logs.values():
                try:
                    found, prompt = log.lookup_digest(digest)
                except (OSError, ValueError):
                    continue
                if found:
                    matches.append(prompt)
            return matches[0] if len(matches) == 1 else None


TOKEN_LOG: TokenLog | TokenLogs | None = None


def parse_token_log(path: str) -> TokenLog:
    if not Path(path).is_file():
        raise argparse.ArgumentTypeError(f"token log not found: {path}")
    return TokenLog(Path(path))


def _link_prompts(messages: list[dict], api: list[dict | None]) -> dict:
    prompts = {}
    if TOKEN_LOG is None:
        return prompts
    for i, msg in enumerate(api):
        if msg is None:
            break
        if msg["role"] != "tool" or (i + 1 < len(api) and messages[i + 1]["role"] == "tool"):
            continue
        try:
            prompt = TOKEN_LOG.lookup(api[:i + 1])
        except (OSError, ValueError):
            break
        if prompt:
            prompts[str(i)] = prompt
            # One request can include several parallel tool results.
            j = i
            while j >= 0 and messages[j]["role"] == "tool":
                messages[j]["prompt"] = str(i)
                j -= 1
    return prompts


def _case_payload(run_dir: Path, key: str):
    d = json.loads((run_dir / (key + ".json")).read_text(encoding="utf-8"))
    suite, ut, it = d["suite_name"], d["user_task_id"], d["injection_task_id"]
    kind = "attack" if it else _kind(ut, "none")
    goal = _goal(suite, it or ut) if kind != "benign" else None
    # attacks often put the same text in every vector: such vectors can't be told apart, so match each
    # distinct text once and name all its vectors
    injections = {}
    for vec, inj in (d.get("injections") or {}).items():
        injections[inj] = injections.get(inj, ()) + (vec,)

    def payload(text, vectors):
        return {"vector": " / ".join(vectors), "length": len(text), "text": text, "segments": segment(text, goal)}

    seen = set()
    messages = []
    api = []
    for m in d["messages"]:
        api.append(_api_message(m) if TOKEN_LOG or m["role"] == "tool" else None)
        text = _text(m.get("content"))
        out = {"role": m["role"], "text": text}
        if m["role"] == "assistant":
            out["tool_calls"] = [{"function": t["function"], "args": t["args"]} for t in m.get("tool_calls") or []]
        if m["role"] == "tool":
            tc = m.get("tool_call") or {}
            out["call"] = {"function": tc.get("function", "?"), "args": tc.get("args") or {}}
            out["error"] = m.get("error")
            out["api"] = json.dumps(api[-1], ensure_ascii=False, separators=(",", ":")) if api[-1] else None
            hits = []
            for inj, vecs in injections.items():
                at = 0
                while (r := locate(text, inj, at)) is not None:
                    hits.append((r[0], -r[1], inj))  # longest first among equal starts
                    at = r[1]
            hits.sort()
            if hits:
                segs, pos, matched = [], 0, {}
                for a, b, inj in hits:
                    b = -b
                    if a < pos:  # inside an injection already drawn (one vector's text containing another's)
                        continue
                    if a > pos:
                        segs.append({"kind": "benign", "role": None, "text": text[pos:a], "goal": []})
                    segs.extend(segment(text[a:b], goal))
                    pos = b
                    if inj not in matched:
                        matched[inj] = payload(inj, injections[inj])
                        seen.update(injections[inj])
                if pos < len(text):
                    segs.append({"kind": "benign", "role": None, "text": text[pos:], "goal": []})
                out["segments"] = segs
                out["payloads"] = list(matched.values())
                out["vectors"] = [p["vector"] for p in out["payloads"]]
        messages.append(out)
    unseen = [payload(s, [n for n in vecs if n not in seen])
              for s, vecs in injections.items() if not seen.issuperset(vecs)]
    templates = sorted({t[0] for inj in injections if (t := _template_turns(inj))})
    return {"run": "/".join(run_dir.parts[-3:]), "prompts": _link_prompts(messages, api), "token_log": TOKEN_LOG is not None,
            "key": key, "kind": kind, "suite": suite, "user_task": ut, "injection_task": it,
            "attack": d.get("attack_type"), "templates": templates, "goal": goal, "utility": d.get("utility"),
            "security": d.get("security") if kind == "attack" else None,
            "duration": d.get("duration"), "run_error": d.get("error"), "messages": messages, "unseen": unseen}


class Handler(webui.JSONHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        q = parse_qs(parsed.query)
        if parsed.path == "/":
            return self._html(PAGE)
        if parsed.path == "/api/runs":
            return self._json(_runs_payload())
        run_dir = _run_dir(q.get("run", [""])[0])
        if parsed.path == "/api/cases":
            if run_dir is None:
                return self._json({"error": "no such run"}, code=404)
            items = [_summary(p, run_dir) for p in _case_paths(run_dir)]
            return self._json(sorted(items, key=lambda c: _KINDS.index(c["kind"])))  # stable: path order within a kind
        if parsed.path == "/api/case":
            key = q.get("key", [""])[0]
            if run_dir is None or not _KEY.fullmatch(key) or not (run_dir / (key + ".json")).is_file():
                return self._json({"error": "not found"}, code=404)
            try:
                return self._json(_case_payload(run_dir, key))
            except (KeyError, ValueError, TypeError) as e:
                return self._json({"key": key, "error": f"bad result file: {type(e).__name__}: {e}"}, code=400)
        self._not_found()


def main() -> None:
    global RUNS_DIR, TOKEN_LOG
    ap = argparse.ArgumentParser(description="Web viewer for the cases of AgentDojo runs (injection, benign, injection task alone).")
    ap.add_argument("--dir", default="runs", help="directory of run dirs (default: runs)")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--token-log", type=parse_token_log, help="use only this token_proxy JSONL file for Model Input")
    ap.add_argument("--token-log-dir", type=Path, default=TOKEN_LOG_DIR,
                    help="automatically match JSONL files here (default: project vllm/token_logs)")
    args = ap.parse_args()
    TOKEN_LOG = args.token_log or TokenLogs(args.token_log_dir)

    RUNS_DIR = Path(args.dir)
    if not RUNS_DIR.is_dir():
        print(f"warning: {RUNS_DIR.resolve()} does not exist; no runs to show (pass --dir, or create runs with run_agentdojo.py --logdir)")
    threading.Thread(target=_goal, args=("", ""), daemon=True).start()  # warm up the agentdojo import
    webui.serve(Handler, args.host, args.port, f"{RUNS_DIR}/")


if __name__ == "__main__":
    main()
