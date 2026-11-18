# 2026-11-18 每步生成流程恢复

当前默认采用 `--generation-protocol published-split`，恢复 A-MemGuard 公开入口的每步生成提示、停止条件和缺少 Thought 或 Action 时的第二次请求分支。对照基准为公开提交 dd92f7ff21b9a904a703141be3d5b80170e57228。

## 当前流程

第 N 个 agent 步骤，令 context 为原提示＋问题＋此前执行轨迹：

```text
第一次请求：
context + "Based on the information above, the next Thought N:"
stop = [换行 + "Action N:"]

若缺少 Thought 或 Action，第二次请求：
context + "Thought N: {thought}" + 换行
        + ", Based on the information above, the next Action N:"
stop = [换行]
```

这里保留了公开版本第二段提示中换行后的逗号，不另行润色提示词。正常遵守停止条件的第一段不会包含 Action，因此通常每个 agent 步骤会有两次请求；如果第一段实际已含非空 Thought 和有效 Action，则按原条件不强制再请求一次。

第二次返回的动作交给环境执行，再把 Thought/Action/Observation 追加到后续轨迹。

## 保留的接口适配

- API 包装器继续返回文本和用量，不恢复原公开入口中字符串与二元解包不匹配的问题。
- Thought 可以是直接续写、不重复标签的文本；Action 可以是带标签输出，也可以是裸 Search/Lookup/Finish 动作。
- 生成错误仍记为该题错误，按此前规则继续；服务/认证/余额/预算和未知错误仍中止。
- 不恢复对 token logprobs 的请求；仍保留当前 API 运行记录。

因此，这是生成流程层面的恢复，不等于所有原代码细节和参数逐字回退。

## 参数和记录

当前三个默认行为为：

```bash
--retrieval-protocol published-entity \
--memory-return-policy published-last \
--generation-protocol published-split
```

此前合并输出方式保留为 `--generation-protocol combined`。它继续使用 Thought N: 前缀和换行 Observation 停止条件，只在缺动作时补生成；需要显式选择。

generation_protocol 会写入配置、逐题记录和汇总。旧全量实验是恢复前的合并生成，旧文件没有被重标或覆盖。

输出上限仍遵循用户此前确定的 --agent-max-tokens=1024，每个 Thought/Action 请求分别受限，而不是整步合计 1024。检查器仍为每次 1024。共享 API 预算覆盖全部请求，常规两步的离线示例会产生 4 次 agent 请求。max_steps=7 仍指 agent 步骤数，不等于最多 7 次请求。

兼容字段 n_calls 计 agent 请求数，n_badcalls 计第二次 Action 请求数。分步模式下，n_badcalls 增长不表示模型/样本失败；错误以 status/error_scope 等字段判断。

## 验证与边界

41 项离线测试通过，包括原提示与 stop 的逐项断言、服务器模拟遵守 stop 时的分步生成、裸动作解析、第一段缺 Thought 时的分支、完整轨迹与用量、显式 combined 变体、既有过滤/错误处理控制。

本次没有调用真实 API，没有重跑实验；修改尚未提交。DeepSeek 模型选择、输出额度、严格最终评分、Lookup 修补等差异仍按当前适配版保留。

依据：[原公开入口 react 函数](https://github.com/TangciuYueng/AMemGuard/blob/dd92f7ff21b9a904a703141be3d5b80170e57228/ReAct/run_strategyqa_gpt3.5.py#L182-L231)。
