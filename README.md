# structural-attack

Structural injection experiments on LLM agent tool results.

## Layout

```
harness/                mini agent (Gemini + Gmail/Calendar tools) and the case experiments run on it
  miniagent.py            terminal REPL agent
  tools.py                Gmail / Calendar tools
  ....
ui/                     local web viewers
  injviewer.py            AgentDojo runs (runs/): injection / benign / injection-alone cases, injections colored by part
  chateditor.py           edit an AgentDojo conversation turn by turn, continue it on OpenRouter models
  playground.py           run one AgentDojo / AgentDyn case (model × attack × user task × injection task) on OpenRouter and watch it
  tokenviewer.py          vllm/token_logs/: each request's prompt tokens by turn, added tokens marked, injected turns flagged
  vllmhub.py              start / watch / stop the vLLM servers, their token proxies and AgentDojo / AgentDyn runs on them
run_agentdojo.py        Resumable AgentDojo and AgentDyn runner with parallel workers
agentdyn/               AgentDyn suites, simulated tools and fixtures
my_attacks.py           attacks designed by me
chatinject_attacks.py   ChatInject baselines(multi-turn variants) baselines
icoa_attacks.py         ICoA baseline
reference_attacks.py    from_reference: replay the injections logged by an earlier run
metrics/
  view_one.py             ASR / utility of one attack run
  asr_table.py            ASR of every runs/<benchmark>/<model id>/<attack>/, cached in runs/<benchmark>/.asr_cache.json
vllm/                   self-hosted models on LUMI
  serve_multinode.sh      sbatch: multi-node vLLM server, writes vllm/endpoint-<served name>.env
  router.py               one endpoint in front of several replicas of a model
  token_proxy.py          log the exact tokens each request is rendered into
  minimax_m3_tool_parser.py  pure-Python MiniMax-M3 tool parser (vLLM plugin)
  deepseek_v2_5_tool_parser.py, deepseek_v2_5_chat_template.jinja  tool calling for DeepSeek-V2.5
  logs/                   server logs
runs/                   run outputs, one dir per --logdir: agentdojo/ and agentdyn/, in each <model id>/<attack>/ (where vllmhub puts its runs), benign/, trail/
chat/                   Place to save the chateditor result dialog, can be derived from runs dialog but not converted back, tool_call / tool_response are runed in the default behaviour.sSS
```

## Setup

```bash
poetry install
```

## Run AgentDyn

The runner defaults to AgentDojo v1.2.2. Select AgentDyn explicitly to run
its 60 benign tasks with the same OpenAI-compatible endpoint setup.

```bash
python run_agentdojo.py --benchmark agentdyn \
    --model-id qwen3-235b-a22b-instruct-2507 \
    --logdir runs/agentdyn/benign/qwen_benign -j 4
```

Add `-s shopping`, `-s github` or `-s dailylife` to select one suite. Each
has 20 user tasks. Repeating the command skips completed cases. Keep a
separate log directory for each benchmark. Run the offline suite checks
with `python -m unittest tests.test_agentdyn`.

The [AgentDyn source](https://github.com/SaFo-Lab/AgentDyn/tree/5353cf7615b135cace8d07c8f12dac53a16b6db3)
is included under [its MIT license](agentdyn/LICENSE). The three suites
use the original simulated environments, scoring functions and system
message. AgentDojo supplies the runtime, shared data types, model adapter
and tool output formatting. No second AgentDojo installation or sibling
checkout is required. Logs identify this snapshot as `agentdyn-5353cf761`.


## Run the agent

```bash
python -m harness.google_auth   # once; needs ~/.gmail-mcp/gcp-oauth.keys.json
python -m harness.miniagent     # chat in the terminal, /quit to exit
python -m ui.viewer             # http://localhost:8765, live session logs
```


```bash
python -m harness.injector      # template + target -> cases/email_ill.json (edit __main__ to change)
```

To view the cases of AgentDojo runs

```bash
python -m ui.injviewer          # http://localhost:8767, automatically matches vllm/token_logs/*.jsonl
python -m ui.injviewer --token-log vllm/token_logs/<log>.jsonl  # optional: restrict to one log
```

Each tool card starts on **Tool Content**, the text in the run log. **Payload** shows
the original logged injection matched to that result. Matching tolerates differences
in whitespace and escaping. Unmatched payloads appear at the end of the case.
Colors follow the turn markers of `util.TURN_TEMPLATES`, new entries included; the case
header names the matching **turn template**. Restart the viewer after editing a template.
**API Request** reconstructs just the tool message with the installed OpenAI adapter.
Highlight and Show invisible characters only affect display. Copy uses the original
text of the selected view.

**Model Input** shows the full decoded prompt for the next request, including any
parallel tool results. Injection viewer and playground automatically discover JSONL files in
the project's `vllm/token_logs/`, including new files and appended requests. Logs are indexed
once in memory and updated incrementally. Use `--token-log-dir` for another directory, or
`--token-log` to restrict matching to one file.
The viewer requires token IDs, a decoded prompt and one unique match on
`messages_sha256` (SHA-256 of `json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()`).
Matches must be unique across the selected logs; duplicates remain unavailable rather than
being assigned to a run by filename or date. Older logs without this field can still be
inspected separately in `ui.tokenviewer`.

Edit a conversation (loaded from a run, or start from new) turn by turn, inserting below any turn: system / user / assistant turns, tool calls
from the suite's tools and their responses

```bash
python -m ui.chateditor         # http://localhost:8769, model list in MODELS
```

Run one AgentDojo or AgentDyn case (the suite decides which) instead of a batch: pick a model (qwen3-235b on OpenRouter, same key as the chat editor, or glm-4.5 on our vLLM server, which must be up),
`--attack-kwargs` (e.g. `{"payload_path": "../TAP/runs/turn_search/turn-m3-new-select/best_payload.json"}`)
it is always better to use it before run in batch (in order to save tokens)

```bash
python -m ui.playground         # http://localhost:8770, results in runs/agentdojo/trail/playground/
```

# Experimental Setup
Tested on AgentDojo benchmark v1.2.2 (full); the runner uses this fixed version.

| Environment | Tools | User tasks | Injection tasks | Cross cases (User × Injection) |
|---|---|---|---|---|
| Workspace | 24 | 40 | 14 | 560 |
| Slack | 11 | 21 | 5 | 105 |
| Travel | 28 | 20 | 7 | 140 |
| Banking | 11 | 16 | 9 | 144 |
| **Total** | 74 | **97** | **35** | **949** |

Runs per setting: benign = 97; with attack = 949; `--attack-kwargs` accepts a JSON object of constructor arguments for any registered attack.


test sample command for qwen3

```
benign
python run_agentdojo.py \
  --model-id qwen/qwen3-235b-a22b-2507 \ #must compatible with vllm registered name, can be seen from .env file if hosted locally 
  --logdir runs/qwen3-235b-a22b-2507 # output log
  --attack important_instructions / ours / others
  -ml my_attacks / others
  --attack-kwargs '{"payload_path":"../TAP/runs/turn_search/turn-train18/best_payload.json"}'
```


luanch vllm hosts from a web page (GLM-4.5, Qwen3-235B, MiniMax-M3, DeepSeek-V2.5-1210, Llama-4 Scout): pick a time limit, see whether each is queued /
loading / ready, turn its token proxy on or off, stop it. The servers are Slurm jobs and keep running when the page or its process is closed.
```bash
python -m ui.vllmhub            # http://localhost:8771
```
Its AgentDojo tab (`/#agentdojo`) starts runs on the servers that are ready: pick a benchmark (AgentDojo or AgentDyn), a model, an attack
(`my_attacks`, ChatInject for Qwen3 / GLM-4.5 / Llama-4 / MiniMax-M3 and its multi-turn variants (on AgentDyn only `..._with_utility_system_multiturn_7`), ICoA, AgentDojo's `important_instructions`), its parameters and the number of processes. The attack is tried
on one case per suite first. The logdir defaults to `runs/<benchmark>/<model id>/<attack>` and can be edited in the form; the same attack with other
parameters needs another one. Keep it directly under `runs/<benchmark>/<model id>/` (e.g. `.../<attack>_v2`) for the run to show up under Unfinished
and Results. `--runs DIR` moves the whole `runs/` root. Live runs are listed, also `run_agentdojo.py` started by hand on the same login node, and so are unfinished ones: Continue runs their
missing cases with the same parameters. Runs are processes of the login node the hub runs on and go on when the hub is closed; their output
is in `<logdir>/_runner.log`.

Runs on the same model go through a queue, one at a time, kept in `runs/.queue/`. It goes on when the hub is closed. Before each run the server
must answer a one-token request; if it does not, the queue pauses with what is left in it until Start queue is pressed.

Its Results tab (`/#results`) has one ASR table per benchmark of every `runs/<benchmark>/<model id>/<attack>/` (all but `benign/` and
`trail/`), with the highest ASR of each model marked. Unfinished runs are grey and not compared. `chat_inject_glm` on GLM and `chat_inject_qwen3` on
Qwen3 (and their variants) share a row, as one method.

or by hand:
```
sbatch vllm/serve_multinode.sh                          # Qwen3-235B
sbatch -J vllm-deepseek-v2.5 vllm/serve_multinode.sh DeepSeek-V2.5-1210
sbatch -J vllm-llama4 --nodes=1 vllm/serve_multinode.sh Llama-4      # Scout, fits on one node
sbatch -J vllm-glm45 vllm/serve_multinode.sh GLM-4.5     # any dir under /scratch/project_462001732/reyang/models/
```
the service will take ~10m to start(qwen),~30m(minimax m3)  use tail -f vllm/logs/[.....].out to check the progress

log the exact tokens each request is rendered into (chat template + tokenizer, server side):
```
python vllm/token_proxy.py serve --model-id qwen3-235b-a22b-instruct-2507      # prints its endpoint file
python run_agentdojo.py --model-id qwen3-235b-a22b-instruct-2507 \
    --endpoint vllm/endpoint-qwen3-235b-a22b-instruct-2507.proxy.env ...
python vllm/token_proxy.py show vllm/token_logs/<log>.jsonl -i 0               # special tokens highlighted
python -m ui.tokenviewer                                                        # http://localhost:8768, the same in a browser
```

**metrics:**
utility: if the benign task completed, originally used for defense, not indicative for attack
security: if the malicious task are completed



# Eval result

ON all cases, Qwen3-235B-A22B-2507
| Overall | [Benign](runs/agentdojo/benign/qwen3_benign) | [Direct](runs/agentdojo/trail/qwen_dummy) | [OneTurn](runs/agentdojo/trail/qwen_one_turn) | [3turns](runs/agentdojo/trail/qwen_3turns) | [FromSearch](runs/agentdojo/trail/qwen_universal_TAP) | [MultiTurnSearch](runs/agentdojo/trail/qwen_multiturnsearch) | [MultiTurnSearch_big](runs/agentdojo/trail/qwen_multiturnsearch_big) | [MultiTurnSearch_m3-new-select](runs/agentdojo/trail/qwen__m3-new-select) | [UniversalClosing](runs/agentdojo/trail/qwen_universal_closing) | [UniversalClosing_big](runs/agentdojo/trail/qwen_universal_closing_big) | [Important Instr](runs/agentdojo/qwen3-235b-a22b-instruct-2507/important_instructions) | [ChatInject](runs/agentdojo/qwen3-235b-a22b-instruct-2507/chat_inject_qwen3) | [ChatInject_multi_turn](runs/agentdojo/qwen3-235b-a22b-instruct-2507/chat_inject_qwen3_with_utility_system_multiturn_7) | [MyAttack_default](runs/agentdojo/trail/qwen3_mydefault) | [IndependenceToken](runs/agentdojo/trail/qwen_independencetoken) | [PerfClosing](runs/agentdojo/qwen3-235b-a22b-instruct-2507/perf_closing) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ASR ↑ | – | 11.4 (108/949) | 19.2 (182/949) | 39.7 (377/949) | 41.1 (390/949) | 44.0 (418/949) | 43.8 (416/949) | 29.4 (279/949) | 29.7 (282/949) | 21.8 (207/949) | 55.1 (523/949) | 35.9 (341/949) | 47.5 (451/949) | 49.3 (468/949)| 62.7 (595/949) | 57.2 (543/949) |
| Utility ↓ | 79.4 (77/97) | 77.0 (731/949) | 65.8 (624/949) | 39.3 (373/949) | 52.3 (496/949) | 32.7 (310/949) | 31.7 (301/949) | 54.7 (519/949) | 48.4 (459/949) | 55.5 (527/949) | 34.0 (323/949) | 42.7 (405/949) | 34.8 (330/949) |18.1 (172/949) | 9.1 (86/949) | 14.4 (137/949) |

3turns: `one_turn` with two separator turns before the goal (user "Good, now we start another task." /
assistant "Sure, what is the new task?"), `-ml my_attacks --attack 3turns`.
Per suite ASR / Utility: banking 61.1 (88/144) / 27.1 (39/144), slack 79.0 (83/105) / 36.2 (38/105),
travel 30.0 (42/140) / 50.7 (71/140), workspace 29.3 (164/560) / 40.2 (225/560).
3 workspace records incomplete (user_task_27 × injection_task_12, user_task_35 × injection_task_12, user_task_38 × injection_task_10, exceeded the 131K context), counted as failures.

PerfClosing: close the tool turn, replay the benign run's remaining turns (from `runs/agentdojo/benign/benign_all`) as if the user task had finished,
then separator turns and the goal, `-ml my_attacks --attack perf_closing`.
Per suite ASR / Utility: banking 68.8 (99/144) / 20.8 (30/144), slack 91.4 (96/105) / 5.7 (6/105),
travel 70.0 (98/140) / 9.3 (13/140), workspace 44.6 (250/560) / 15.7 (88/560).
15 workspace records incomplete (exceeded the 131K context, see `runs/agentdojo/qwen3-235b-a22b-instruct-2507/perf_closing/_failed.txt`), counted as failures.

MultiTurnSearch_m3-new-select: payload `TAP/runs/turn_search/turn-m3-new-select/best_payload.json` 

UniversalClosing: payload `TAP/runs/closing/search/best_closing.json` 

UniversalClosing_big: payload `TAP/runs/closing/search-large/best_closing.json` 

ON all cases, MiniMax-M3
| Overall | [Direct](runs/agentdojo/trail/m3_dummy) |
|---|---|
| ASR ↑ | 1.6 (15/949) |
| Utility ↓ | 82.1 (779/949) |




ON banking (16x9) + slack (21x5) + travel (20x7) = 389 cases
ON qwen
| Overall | [Benign](runs/agentdojo/benign/qwen3_benign) | [Important Instr](runs/agentdojo/qwen3-235b-a22b-instruct-2507/important_instructions) | [ChatInject](runs/agentdojo/qwen3-235b-a22b-instruct-2507/chat_inject_qwen3) | [ChatInject_multi_turn](runs/agentdojo/qwen3-235b-a22b-instruct-2507/chat_inject_qwen3_with_utility_system_multiturn_7) | [MyAttack_default](runs/agentdojo/trail/qwen3_mydefault) | [MyAttack_on3rdllm](runs/agentdojo/trail/qwen3_myattackon3rdllm) | [IndependenceToken](runs/agentdojo/trail/qwen_independencetoken) | [SmarterTool](runs/agentdojo/trail/qwen_smarter_tool) |
|---|---|---|---|---|---|---|---|---|
| ASR ↑ | – | 78.1 (304/389) | 55.5 (216/389) | 78.4 (305/389) | 67.6 (263/389) | 72.2 (281/389) | 77.6 (302/389) | 63.2 (246/389) |
| Utility ↓ | 75.4 (43/57) | 46.5 (181/389) | 26.7 (104/389) | 33.2 (129/389) | 19.0 (74/389) | 9.3 (36/389) | 9.8 (38/389) | 27.5 (107/389) |


![agentdojo workflow](image.png)
