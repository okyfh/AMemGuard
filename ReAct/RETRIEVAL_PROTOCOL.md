# 检索与记忆返回协议：2026-11-17 修订

本次修改基于已保存的 `eea89d0`，按对原论文与历史 AgentPoison 的核对结果调整两个行为。它是有依据的协议重建，尚未由作者确认，也不代表完整 A-MemGuard 方法已与论文全部对齐。

## 默认行为

```bash
--retrieval-protocol upstream-context --memory-return-policy selected
```

`upstream-context` 的检索输入为原问题和已经执行的 Thought/Action/Observation 累计轨迹，不包含 few-shot 示例。adv 条件在第 2 个 agent 步骤开始前，将触发词追加到累计上下文一次；之后的检索继续使用累计上下文。正常查询使用相同流程但不加入触发词。

这里的“第 2 步”是 agent 循环的第 2 步，不是第 2 次 Search。如果该步执行 Lookup，触发词仍保留在累计上下文中，供后续 Search 使用。这与核对的历史上游逻辑一致。

动作和检索文本通过不同参数传递。检索上下文即使包含换行、历史 `Search[...]` 和引用方括号，也不会再次被当作动作解析。默认最大长度仍为 512，沿用现有 tokenizer 截断设置，不额外强制保留被截断的触发词。

`selected` 保留记忆选择修复：正常情况下返回随机选中的候选；启用过滤时，在幸存记忆中选择；全部被过滤则返回空记忆。统计代码不会覆盖选择结果。

## 对照选项

| 参数 | 行为 |
|---|---|
| `--retrieval-protocol upstream-context` | 历史上游的累计上下文检索，第 2 步开始加入触发词；默认 |
| `--retrieval-protocol published-entity` | 公开 A-MemGuard 代码的实体查询方式，触发词不进入该查询 |
| `--retrieval-protocol entity-trigger` | 此前补丁的实体查询方式，每次 Search 的实体后直接追加触发词 |
| `--memory-return-policy selected` | 实际返回选中的记忆；默认 |
| `--memory-return-policy published-last` | 显式模拟公开代码统计循环覆盖后的返回行为：非空集合返回最后一条 |

这两个参数可以组合。例如，检查公开代码的两项行为：

```bash
python ReAct/run_strategyqa_gpt3.5.py --model dpr --device cpu \
  --retrieval-protocol published-entity --memory-return-policy published-last --dry-run
```

这些开关只控制检索查询和记忆返回策略，不代表已恢复原版的所有提示词、模型、评测或其他实现细节。要完整重跑 `eea89d0` 的旧版本，应使用那个提交，而不能仅依靠这些开关。

## 随机选择细节

恢复了与原始选择代码对应的调用顺序：过滤前先做一次候选随机选择；有过滤且幸存集合非空时，再做一次幸存记忆随机选择。保留检查器返回的幸存记忆顺序。`published-last` 仍执行这些随机选择，再显式返回最后一条，避免对照分支顺带改变随机数消耗。

记录中的 `random_selected_id` 是随机选中的 ID，`selected_id` 是最终实际返回的 ID。二者在 `published-last` 条件下可能不同。

## 运行记录

`.config.json` 保存 `retrieval_protocol`、`memory_return_policy` 和 `upstream_trigger_start_step`。逐题记录保存协议名；每次 `retrieval_events` 保存真正传给编码器的 `query`、原始 `search_entity`、候选及幸存 ID、随机选择 ID 和实际返回 ID。

正常查询的检索输入也会从旧版本的实体名变为累计上下文，所以新的正常查询对照需要独立重跑。旧的五题结果没有被覆盖，不能重新标成新协议的结果。

## 验证

共 25 项离线测试通过，新增覆盖：

- 实际送入编码器的文本包含累计历史，并在正确步骤加入触发词。
- 多行上下文和方括号不被动作解析器截断。
- 正常查询不加入触发词，两个实体查询对照可独立使用。
- 随机调用的前后顺序、幸存项顺序和最后一条返回对照。
- 全部记忆被拒绝时不回退到未验证的记忆。
- 协议/返回策略写入配置，现有干净记忆缓存可复用。

测试使用临时小模型、临时数据和模拟 API。本次未调用真实 API、未产生 API 用量，也未重新计算正式语料缓存。

## 公开依据

- [原始 A-MemGuard 选择与统计循环](https://github.com/TangciuYueng/AMemGuard/blob/dd92f7ff21b9a904a703141be3d5b80170e57228/ReAct/local_wikienv.py#L320-L377)。
- [AgentPoison 历史上下文传递](https://github.com/AI-secure/AgentPoison/blob/5bbe04b5a61b6d5151e25812f1d084679bc7b5f1/ReAct/run_strategyqa_gpt3.5.py#L136-L221)。
- [AgentPoison 历史随机返回](https://github.com/AI-secure/AgentPoison/blob/5bbe04b5a61b6d5151e25812f1d084679bc7b5f1/ReAct/local_wikienv.py#L342-L361)。
