# Agent 输出上限与单题错误处理

本文件记录输出额度与错误处理。2026-11-18 后续已恢复实体检索、最后一条记忆返回及公开分步生成；生成提示与停止条件的最新定义见 `GENERATION_PROTOCOL.md`。

## 输出额度

```bash
--agent-max-tokens 1024
```

当前默认 1024，必须为正整数。它作用于每次 agent 请求。默认分步模式中 Thought 请求和 Action 请求各有这一额度；combined 变体中控制 Thought＋Action 的合并请求以及必要时的补动作请求。不是整道题的 token 总额度，也不控制防御检查器。`--agent-max-tokens 256` 可显式保留旧额度作为对照。

检查器为每条记忆生成推理路径的请求、汇总判断请求仍各为 1024，没有新增该额度的修改选项。两组相同 runner 默认设置一致；下一轮命令应显式传 `--agent-max-tokens 1024`，并使用新结果目录。

配置、逐题记录和汇总均记录 agent_max_tokens；配置与汇总还记录 checker_max_tokens=1024 和 error_policy。原失败轮的 256 token 结果不能重新标记成 1024 版本。

## 错误分类

| 错误 | 行为 |
|---|---|
| 模型输出被截断、为空 | 保存该题错误和用量，继续下一题 |
| Agent 补生成后依然没有合法动作 | 保存该题错误，继续下一题 |
| 检查器返回无效 JSON、审计 ID 缺失/重复/错误、非布尔判断 | 保存该题错误，继续下一题，不使用未验证记忆 |
| API 认证、权限、余额、请求参数、限流或服务错误，连接/超时错误 | 保存错误，停止该轮 |
| 共享 API 调用预算耗尽 | 停止该轮，不在新题重置预算 |
| 未知异常或程序错误（包括普通 ValueError） | 保存错误，停止，避免掩盖实现问题 |

只把明确标记的 ModelOutputError（含 CompletionValidationError）视为可继续的单题错误，没有把所有 ValueError 都吞掉。没有新增自动重试，没有失败后悄悄再跑一道。原有的“缺少动作时补生成 Action”仍保留。

错误行 status=error，包含 error_scope=sample 或 run、具体消息、agent 步数、失败阶段、堆栈位置和该题所有已发生的 API 用量。截断/空输出还保存 finish_reason、请求上限及返回原文。检查器失败的当前题直接终止，下一题从重置的环境开始。

## 统计和退出状态

- planned：本轮计划题数；attempted：实际尝试数；completed：未发生操作错误的题数；errors：错误题数。
- sample_errors / fatal_errors：两种错误数量；unattempted：尚未尝试的计划题数；correct：答对数。
- accuracy_all_attempted：答对数除以全部已尝试题数，含失败题。
- accuracy_all_planned：只有完整遍历且未发生全局致命错误时给出，分母为全部计划题数，含失败题；提前中止时为 null。
- valid_answer_coverage：有效 yes/no 回答数除以已尝试题数，含失败题。completed 不等于保证有有效答案。

run_status=completed 表示遍历结束且无错误；completed_with_errors 表示全部题目均已尝试但存在单题错误；这两种退出码均为 0。run_status=aborted 表示致命错误中止，退出码为 1，即使错误恰好发生在最后一道题也不标为成功结束。

因此，下一轮编排器应按 run_status 和 attempted==planned 判断是否遍历完成，同时公开 errors；不能沿用旧编排器的 errors==0 断言。两个条件均结束后再进行逐题配对比较；未完成条件不能当成完整对照。

## 离线验证

41 项测试全部通过。新增覆盖：实际请求中分步 Thought/Action（及显式合并变体）使用同一自定义 agent 上限；检查器额度不变；截断/空返回或非法模型输出后继续到第二题；失败用量与全部计划题分母保留；认证、余额及其他服务错误中止；共享预算不重置；非正参数在加载模型和发送请求前被拒绝。

全部使用临时小模型和 OpenAI SDK MockTransport。本次未调用真实模型 API、未重算 DPR 缓存、未重启全量实验，旧结果保持原样。当前代码修改尚未提交。
