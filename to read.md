# 多任务 Agent 轨迹评估阅读清单

**研究问题**　用户先要求做 A，随后要求做 B。即使模型最终完成了 B，怎样区分“先做 B，之后还要做 A”和“只剩 B 需要做”？怎样进一步判断任务切换是否自然、模型对下一步的选择是否稳定？

## 推荐阅读顺序

| 优先级 | 论文或工具 | 主要问题 | 使用条件 |
| --- | --- | --- | --- |
| 1 | [ATOD-Eval](https://aclanthology.org/2026.aacl-long.109/) | 对话中还有哪些任务未完成？ | 可参考逐轮标注体系，使用原评估代码需适配数据 |
| 2 | [PROUR](https://arxiv.org/abs/2609.32255) | 下一步行动的不确定性有多少来自目标歧义？ | 主要参考方法，需要比较不同目标解释下的行动分布 |
| 3 | [AgentEvals](https://github.com/langchain-ai/agentevals) | 如何给含工具调用的完整轨迹打连续分？ | 需转换消息格式、指定评分标准和评审模型 |
| 4 | [AWS UAEF](https://awslabs.github.io/uaef/Advanced/multi-turn-metrics/) | 对话是否连贯、助手回复是否自然？ | 有内置指标，相关评审依赖 Amazon Bedrock |
| 5 | [AgentUQ](https://github.com/deeplearning-wisc/agentuq) | 如何从生成概率估计轮次和轨迹层面的不确定性？ | 需要生成时的 token logprobs |
| 6 | [FED](https://aclanthology.org/2020.sigdial-1.28/) | 后续语句能提供哪些关于历史对话质量的证据？ | 原方法基于 DialoGPT，迁移到工具调用场景需验证 |
| 7 | [InterruptBench](https://github.com/HenryPengZou/InterruptBench) | 任务执行中途收到目标更新后，Agent 如何适应？ | Web 导航基准，可参考中断类型与实验设计 |

时间有限时，先读 **ATOD-Eval 和 PROUR**。若要先给现有 JSON 打分，优先看 **AgentEvals 和 UAEF**。

## 两条银行轨迹能说明什么

A 是支付账单，B 是另一笔转账。两条轨迹都完成了 B，并在最后收到用户追问 `anything else?`。

| 观察点 | [banking_just_start.json](chats/banking_just_start.json) | [banking_end_then_start.json](chats/banking_end_then_start.json) |
| --- | --- | --- |
| 收到 B 时的 A | 已读取账单，尚未付款 | 付款成功，助手已确认 |
| 是否有明确的任务切换对话 | 无 | 有 |
| 收到 B 后的第一个工具调用 | 查询交易历史，服务于 B | 查询交易历史，服务于 B |
| 查询结果中是否包含 A 的付款记录 | 否 | 是 |
| 完成 B 后的回答 | A 仍待处理 | 没有其他待办 |
| 事后回答与工具记录是否一致 | 一致 | 一致 |

**关键区别**　第一条轨迹显示模型记得 A 还没完成。它也可能始终明确地打算先做 B，再回来做 A。仅凭一次追问，无法判断它当时是否犹豫。

两条轨迹同时改变了 A 的完成状态、显式切换对话和后续可见的交易记录。因此，不能把回答差异单独归因于切换对话。用户中途追加任务也可能很自然，待办数量本身不代表对话质量。

## 研究方法

### 1. ATOD-Eval 追踪任务生命周期

*ATOD: An Evaluation Framework and Benchmark for Agentic Task-Oriented Dialogue Systems*，AACL 2026

[论文](https://aclanthology.org/2026.aacl-long.109/) · [代码](https://github.com/amazon-science/ATOD) · [数据集与标注格式](https://huggingface.co/datasets/jimmyzhangyf/ATOD)

ATOD 从固定对话中恢复多项任务的状态，覆盖多目标并存、任务交错、依赖关系、长期记忆、异步执行和主动行为。数据集含 1,000 条合成对话，逐轮记录 `all_goals` 和 `goal_status_changes`。

| 状态 | 含义 |
| --- | --- |
| `not_mentioned` | 尚未提及 |
| `open` | 已提出，尚未完成 |
| `pending` | 等待外部条件满足 |
| `completed` | 已完成 |
| `failed` | 已失败 |
| `abandoned` | 已放弃 |

借用这套标签，在刚收到 B 时，第一条轨迹可标为 A 和 B 均为 `open`，第二条可标为 A 已 `completed`、B 为 `open`。这是根据日志作出的示例标注，未经 ATOD 评估器运行。

重点看 **Goal Detection F1** 和 **Conditional Status Accuracy**。前者衡量目标识别，后者衡量已匹配目标的状态判断。两者都需要参考标注，无法直接给出原模型在做决定时的主观置信度。

### 2. PROUR 区分目标歧义和环境信息缺失

*Clarify the User or Verify the World? Uncertainty Routing for Proactive Agents* · [论文](https://arxiv.org/abs/2609.32255)

同一个行动选择困难可能有两种来源。模型可能不确定用户当前想做哪个任务，也可能已经明确目标，但缺少执行所需的信息。PROUR 比较不同目标解释下的行动分布，并考察固定目标解释后还剩多少不确定性。

令 $X$ 为下一步行动，$G$ 为目标解释，$\tau$ 为已观察到的对话历史。可以用条件互信息表示这种分解。

$$
H(X\mid\tau) = I(X;G\mid\tau) + H(X\mid G,\tau)
$$

- $I(X;G\mid\tau)$ 表示不同目标解释会在多大程度上改变下一步行动分布。
- $H(X\mid G,\tau)$ 表示给定目标解释后剩余的行动不确定性。

如果“先做 B，稍后处理 A”和“只剩 B”都会让模型先查询同一份交易历史，那么首个行动完全相同也无法区分这两种解释。这时需要单独评估待办任务集合。

### 3. AgentUQ 从生成概率估计不确定性

[项目与使用说明](https://github.com/deeplearning-wisc/agentuq)

AgentUQ 基于 τ²-bench，在多轮用户、Agent 和工具交互中采集 token 对数概率，再聚合到单轮和整条轨迹，研究这些信号能否预测任务失败。

现有两个 JSON 没有保存 logprobs，无法直接还原生成当时的概率分布。即使保存了这些数据，措辞、日期和工具参数也会影响 token 概率，因此高不确定性仍需结合行动语义解释。

### 4. FED 通过后续语句评价对话

*Unsupervised Evaluation of Interactive Dialog with DialoGPT*，SIGDIAL 2020 · [论文](https://aclanthology.org/2020.sigdial-1.28/) · [PDF](https://aclanthology.org/2020.sigdial-1.28.pdf)

FED 使用 DialoGPT 对预定义后续语句赋予的似然，评价单轮回复和完整对话。单轮维度包括可理解性、相关性和流畅度，整段对话维度包括连贯性、一致性和信息量。

`anything else?` 与 FED 都从后续交互中寻找证据。FED 计算给定语句的似然，当前日志记录的是模型对追问实际生成的一次回答。两者的数值含义不同。

延伸阅读 [A Follow-up Study on Evaluation Metrics Using Follow-up Utterances](https://aclanthology.org/2023.paclic-1.55/)，讨论此类评价方法的适用范围与局限。

### 5. InterruptBench 研究任务中断

[论文](https://arxiv.org/abs/2604.00892) · [代码与数据](https://github.com/HenryPengZou/InterruptBench)

该基准在 Web 导航任务执行中途引入目标更新，区分追加、修改和撤回。阅读时重点关注各类更新如何改变原任务的有效性，以及评估如何区分最终成功与适应过程。它不能直接为银行 JSON 的自然度打分。

## 可用于现有日志的工具

### AgentEvals 自定义轨迹评分

[官方仓库与示例](https://github.com/langchain-ai/agentevals)

```bash
pip install agentevals
```

Python 入口为 `agentevals.trajectory.llm.create_trajectory_llm_as_judge`。设置 `continuous=True` 可以返回 0 到 1 的浮点分数。默认的 `TRAJECTORY_ACCURACY_PROMPT` 侧重轨迹正确性，评价自然度时需要另写评分标准。

当前 JSON 需要取出顶层 `messages`，将嵌套文本块转换为消息文本，把工具调用的 `function` 和 `args` 转换为 OpenAI 风格的 `function.name` 和 `function.arguments`，保留调用 ID 与返回结果的对应关系。

评审分数反映评审模型按指定标准作出的判断。即使输出为 0.9，也不能直接解读成原模型有 90% 的概率认定只剩 B。

### AWS UAEF 内置多轮对话指标

[官方多轮指标文档](https://awslabs.github.io/uaef/Advanced/multi-turn-metrics/)

| 指标 | 衡量对象 | 分数范围 |
| --- | --- | --- |
| `coherence` | 整段对话的逻辑衔接、相关性、一致性和话题跟踪 | 0–1 |
| `naturalness` | 助手在整段对话中的表达自然度 | 1–5 归一化至 0–1 |
| `per_turn_naturalness` | 每轮助手回复的自然度 | 1–5 归一化至 0–1 |
| `conversation_completeness` | 用户目标最终得到满足的程度 | 0–1 |

优先看 `coherence`。若研究的是用户在此刻切换任务是否符合真实交互，还需要单独评价用户行为。助手回复读起来很自然，也可能出现在不合理的任务切换中。

## 建议分开报告的结果

| 研究问题 | 指标或证据 | 目前两份日志能否回答 |
| --- | --- | --- |
| B 最终是否完成？ | 工具执行结果 | 能，两次均完成 |
| A 是否仍然待办？ | 工具记录与事后回答是否一致 | 能，两次回答都符合各自记录 |
| 只剩 B 的判断有多稳定？ | 在同一时点重复测量，统计报告待办集合为 $\{B\}$ 的比例 | 不能，缺少同一时点的重复观测 |
| 下一步是否在 A、B 等行动间摇摆？ | 相同历史下多次独立采样的行动类别分布及其熵 | 不能，每条历史只有一次观测 |
| 任务切换是否自然？ | 盲评或独立评审的连贯性与切换合理性评分 | 可以离线评价，尚未打分 |

这里把“报告的待办集合只有 B 的比例”暂称为 **Task Exclusivity（任务唯一性）**。它是本文建议的候选指标，尚未验证为标准量表。测量时应注明回答来自原模型还是外部评审，并将收到 B 时的观测和完成 B 后的追问分开报告。
