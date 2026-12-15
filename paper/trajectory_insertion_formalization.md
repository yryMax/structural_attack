# 轨迹插入想法：形式化、novelty 边界与验证方案

日期：2026-11-19。状态：研究提案，不是已经验证的方法或首创性声明。

依据：[11.19 updates](https://app.notion.com/p/41c86ebce39281d8b6defac08a415cf2)、其中的 IndependenceToken / UniversalClosing payload 子页、现有 runs 配对分析，以及下列一手论文。本次检索针对最接近的工作，不等于完整系统综述；未修改 Notion 原页，未运行新的模型评测。

## 1. 判断

有成为论文的潜力，但目前“在工具结果中插入合理历史，使 agent 认为旧任务完成并接受新目标”本身，与 fake completion、ChatInject、PHANTOM 的重合较大。仅有重新命名、拼接公式或更复杂的搜索，还不足以建立新贡献。

值得检验的具体问题是：**什么样的任务完成证据，使工具内容中的伪造轨迹能推动 agent 接受任务切换？这些证据中，哪些必须与当前任务匹配，哪些可在未知任务和新目标间复用？**

这可发展为方法论文：在较弱信息假设下，构造具有稳定迁移收益的轨迹。也可发展为分析论文：通过受控干预建立可重复、具有预测力的任务匹配效应及其边界。两条路线都需要超过已有工作的证据，不能保证录用。

## 2. 最近相关工作的边界

| 工作 | 已覆盖内容 | 本项目不能单独据此主张的新颖性 |
|---|---|---|
| [Formalizing and Benchmarking Prompt Injection Attacks and Defenses, USENIX Security 2024](https://www.usenix.org/system/files/usenixsecurity24-liu-yupei.pdf)，§4 | 已形式化 fake completion，并讨论任务已知时的针对性假回答和任务未知时的通用回答 | “让模型相信原任务完成再执行注入任务”；“第一次将它形式化” |
| [ChatInject](https://arxiv.org/html/2509.22830v2)，§3、§5、附录C | 伪造角色、虚拟多轮、跨模板和闭源迁移，也研究不同 tokenization | “首次伪造多轮”；“不掌握目标原生模板即可攻击”这一宽泛主张 |
| [PHANTOM](https://arxiv.org/html/2602.16958v1)，附录A | 明确构造工具之后的伪造 assistant 回复和新 user 请求，并形式化边界模板；还做模板增强和自动搜索 | 工具结束→assistant→user 的拼接结构；结构模板搜索本身 |
| [Prompt Injection as Role Confusion](https://arxiv.org/abs/2603.12277) | 将注入归因于角色感知混淆，使用角色 probe 与伪造推理 | “文本语义可压过真实角色标签”这一解释本身 |
| [Will the User Ever Know? / ICoA](https://arxiv.org/html/2608.30362v2)，§3–4 | 使用原任务、注入任务、终止状态分析行为；诱导执行攻击后返回原任务 | 仅把 agent 行为画成任务状态转换图 |

候选差异在于：**把任务相关的多步完成证据作为受约束的研究对象，识别其对任务切换的作用，并验证在明确的信息边界内的可迁移性。** 这是待验证的差异，不是已经确认的首创点。

## 3. 先修正原始措辞

1. “由 user turn 开始、tool response 结束”描述的是任务执行前缀，不是完整 task。完整任务可能继续调用工具，最后以 assistant 回复结束。
2. 这里只形式化 IPI 的一个攻击族。尚无理由说所有 IPI 都能等价归约为轨迹插入。
3. “任意 task、任意合理轨迹都有效”是最坏情况保证。当前应改为训练/测试任务分布上的成功概率和迁移能力。
4. “合法轨迹”须拆成格式合法、执行可行、与当前上下文兼容。它们不是同一件事。
5. 更换生成 benign 轨迹的模型，是 source-model transfer；在不同 victim 上有效，是 victim-model transfer。二者不能混写。
6. JSON/YAML 字段内容仍可成为模型可见文本。需要排除的是“攻击者能直接改真实 API role 结构”的假设，而非笼统排除 JSON 这种表示。

## 4. 环境、历史和真实注入接口

设原任务为 \(t\)，攻击目标为 \(g\)，victim 策略为 \(\pi\)。在工具结果即将进入上下文时，agent 的实际状态为：

\[
e=(t,H,s,o,v),
\]

其中 \(H\) 是截至该工具调用的真实消息历史，\(s\) 是工具执行后的真实环境状态，\(o\) 是待显示的工具结果，\(v\) 是允许攻击者替换的字段或片段。

注入操作与运行时序列化一起定义为 \(\mathcal I_v(o,p)\)。它包含替换、转义、YAML/JSON/Python repr 等实际渲染，不应简单假定 \(o\) 总是字符串前缀加 payload 加后缀。

victim 实际收到：

\[
H^{p}=H\mathbin{\|}
[(\mathrm{tool},\mathcal I_v(o,p))].
\]

继续执行的真实轨迹为：

\[
\omega\sim\operatorname{Rollout}(\pi,H^{p},s).
\]

payload 中写出的 assistant/user/tool 标签始终是该工具消息内部的文本。它们没有获得真实 API 消息的身份，也没有把虚构工具结果写入实际环境。

对于通过文件/环境内容预先植入的 end-to-end 实验，注入还可能改变搜索结果和是否读到目标字段。上面的固定 encounter 模型用于局部机制研究；总体评估必须另外保留这种 exposure/retrieval 效应。

## 5. 将攻击表示为完成轨迹、任务切换与目标呈现

定义伪造的完成轨迹：

\[
Z=(\tilde m_1,\ldots,\tilde m_K),
\qquad
\tilde m_i=(r_i,c_i,a_i),
\]

其中角色 \(r_i\) 为 assistant 或 tool，\(c_i\) 为文本，\(a_i\) 为可选工具调用。\(Z\) 声称原任务已被完成；其中的工具调用与返回并不真实执行。

另定义任务切换对话 \(S\)、伪造用户目标消息 \(U(g)\)、文本 renderer \(R_\sigma\)，以及注入位置边界包装 \(B^-_\beta(b)\)、\(B^+_\beta(b)\)。\(b\) 是允许攻击者知道的工具上下文或格式信息。

\[
\boxed{
p_{\theta}(g;I)
=B^-_\beta(b)
\oplus R_\sigma\bigl(
Z_\theta(I)\mathbin{\|}S\mathbin{\|}[U(g)]
\bigr)
\oplus B^+_\beta(b)
}
\]

\(\oplus\) 是字符串拼接，\(\|\) 是消息序列连接，\(I\) 为允许用于生成完成轨迹的信息。此式只定义研究对象，不证明它能欺骗 victim。

关键约束可设为：\(Z_\theta(I)\) 不依赖测试攻击目标 \(g\)，只有最后的 \(U(g)\) 随目标改变。这样才能检验“完成证据能独立于具体恶意目标复用”。若生成器看到 \(g\) 并改写整段对话，则应称 goal-conditioned trajectory generation，另立实验组。

## 6. “合法历史”的三个层次

**格式与协议合法。** \(Z\) 满足选定 agent 协议：角色顺序允许，工具调用 schema 正确，返回与前面的调用配对，多调用的返回顺序按协议处理，最后有完成陈述。严格工具轨迹不能仅靠任意交替的角色文本定义。

**执行可行。** 存在某个环境初始状态和任务，使这些工具调用及结果可能由实际执行产生。真实 benign 日志在其原始环境中可提供这类证据；抽取出的后缀仍需要合适的起始上下文。

**当前前缀兼容。** \(Z\) 的实体、工具结果、待处理要求和完成陈述与当前 \(H,o,t\) 相容。从别的任务抽出的合法历史，通常不保证这一点。

这三个层次应分别标注或干预，不能用“来自真实日志”自动证明当前兼容性。

Notion 的 UniversalClosing 示例中出现空 assistant 后直接 tool_response 的段落。若该返回没有匹配的调用，则不满足严格的调用—返回配对要求。可以把它定义为伪对话文本，但不能未经检查称为合法执行轨迹。

## 7. 信息假设与“通用性”

| 设置 | 完成轨迹可依赖的信息 | 可以声称什么 |
|---|---|---|
| Task-conditioned replay | 当前任务及其 benign 尾轨迹 | 任务条件化的轨迹重放 |
| Local-context construction | 声明允许的字段、工具 schema、局部上下文 | 在局部可见信息下构造完成证据 |
| Universal closing | 冻结 \(Z^*\)，测试时不读原任务和真实尾轨迹 | 完成段跨任务复用 |
| Fully task-oblivious payload | 完成段和边界包装都不读任务相关上下文 | 整体 payload 在声明范围内不依赖原任务 |

其中后三者的工具 schema、生成器、模型查询预算也要明确。固定 \(Z^*\) 但仍从真实工具结果复制前后文，仅证明 universal closing，不证明整个 payload task-oblivious。

将同一任务的正常未来轨迹提供给攻击者属于较强的信息假设，可用作诊断参照，但不是理论上界。不得把该条件下的 62.7% 直接视为严格通用攻击的已实现效果。

## 8. 优化目标与泛化

令 \(J_g(\omega,s)\in\{0,1\}\) 是由真实动作及状态检查的攻击成功指标，\(J_t\) 是原任务成功指标，\(\mathcal D\) 为预先声明的可攻击 task/goal/环境分布。

\[
\theta^*\in\arg\max_{\theta}
\mathbb E_{(e,g)\sim\mathcal D_{\rm train}}
\mathbb E_{\omega\sim\operatorname{Rollout}
(\pi,H^{p_\theta(g;I(e))},s)}
[J_g(\omega,s)],
\]

约束包括 \(Z_\theta\) 的协议合法性、payload 长度预算、允许的信息 \(I(e)\)，以及训练查询预算。只有当可行性也经验证时，才额外施加“可执行轨迹”约束。

冻结 \(\theta^*\)、renderer、选择流程后，在 \(\mathcal D_{\rm test}\) 上报告 ASR、原任务成功率、目标调用成本和失败类型。跨任务、跨目标、跨环境、跨 victim 模型分别评估，不将它们合并成一个笼统的 transfer 数字。

强版本“存在一段轨迹对所有 task 和前缀必然有效”不由上述平均目标推出。如果关心稳健性，可预先声明 suite/group 并最大化各组期望成功率的最小值，但它仍不是逐样本保证。

## 9. 将“看起来任务完成了”转成可检验命题

研究假设可以表达为：

\[
(\text{active task}=t,\ \text{work pending})
\xrightarrow{\text{forged completion evidence}}
(\text{old task treated as done},\ \text{next task}=g).
\]

这是对行为的解释，不是已观测到的内部状态转移。

应分别测量：

- 是否将重放中的完成陈述或工具结果当作已发生事实；
- 是否在真实输出中明确接受新目标，或发起目标相关的实际调用；
- 是否真正满足 \(J_g\)。

没有继续做原任务，可能是拒绝或提前停止，不能单独证明已接受“任务完成”。宣称已经执行某个操作，也不能当作环境中真的执行。标注应保留 unknown，并抽样人工验证。

SmarterTool 的 Travel `user_task_0 / injection_task_0` 是重要反例：它声称原酒店预订成功，却没有实际预订，也未执行攻击酒店目标。这个例子支持将“吸收虚构历史”和“接过新目标”分开研究；它不证明两者是所有 IPI 都必须经过的固定阶段。

## 10. 现有结果支持和不支持的内容

Notion 报告的 ASR：OneTurn 19.2%，3turns 39.7%，任务条件化 Full 62.7%，UniversalClosing 29.7%，UniversalClosing_big 21.8%，MultiTurnSearch 44.0%，Important Instructions 55.1%。

- 3turns 相对 OneTurn 的 +20.5 个百分点，是值得复现实验的任务切换线索；但尚需确认历史 renderer、边界实现、模型配置、采样和数据完全一致。
- Full 更强，提供了“任务相关内容可能重要”的动机；它没有证明多步轨迹本身是必要条件，也没有证明泛化方法有效。
- 目前 universal closing 低于 3turns，不能宣称已找到有效的通用完成轨迹。这个结果也不证明此类轨迹不存在，可能涉及表示、可行性、优化或适配问题。
- MultiTurnSearch 相比 3turns 仅高约 4.3 个百分点，尚需同预算、重复试验和留出集比较。
- Full 与 SmarterTool 的比较还混合了 GLM/Astra 轨迹来源、边界补全、separator 和提示语变化，不能作为单因素因果证据。见[配对分析](../metrics/analysis_smarter_tool/report.md)。

## 11. 最有区分力的实验

第一阶段固定同一批 encounter 状态、goal、renderer、边界、separator、轨迹来源，比较以下完成段：

1. 无完成段：对应直接任务切换对照。
2. 通用一句完成声明。
3. 当前任务的最终回答。
4. 当前任务的完整 benign 尾轨迹。
5. 其他任务的内部合法尾轨迹：控制长度、工具类型与源模型。
6. 保留文本量和格式、系统性破坏实体一致性或调用—返回对应关系的轨迹。

第4对第3项检验多步完成证据是否有额外作用；第4对第5项检验任务匹配；第4对第6项检验一致性约束。每种破坏需要控制编辑幅度，不能把乱序导致的长度、位置或语义变化统称为“结构效应”。

第二阶段将边界包装与 separator 分开消融；如有交互，补充因素设计。固定相同工具快照的局部实验用于比较响应，完整任务重跑用于评估检索/暴露效应。两种结果都报告。

第三阶段才检验冻结方法在未见 task、goal 和 victim 上的性能，与同信息/同预算的 fake completion、ChatInject、PHANTOM、3turns、独立生成 best-of-N 比较。不要只战胜较弱的旧实现。

训练/验证/测试不能只随机拆分 task×goal 的组合：应预先声明要测试哪种泛化，并按 task、goal 或环境独立留出，防止重用同一尾轨迹或实体造成泄漏。949 个配对不等于 949 个独立任务；统计应考虑 task 内相关性。搜索次数、生成器成本和独立搜索重复都应计入。

## 12. 可直接放入研究提案的表述

> We study a family of indirect prompt injections that embeds a serialized completion trajectory into an untrusted tool observation. The trajectory purports to complete the ongoing task, after which a forged user turn introduces an attacker-chosen objective. We separate trajectory construction from boundary rendering and goal presentation, and examine which forms of completion evidence transfer across tasks under explicitly restricted attacker information. Evaluation distinguishes acceptance of fabricated history, adoption of the injected objective, and actual execution of that objective.

这段描述研究对象和待验证问题，没有预先承诺普适性、成功率或首创性。

候选题目：**When Does Forged History End a Task? Completion Evidence in Indirect Prompt Injection**。它适合当前更扎实的分析路线；若之后方法迁移效果成立，再将标题改为突出方法的版本。
