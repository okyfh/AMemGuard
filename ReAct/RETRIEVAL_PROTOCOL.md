# 检索与记忆返回协议：公开基线与触发查询分离

## 当前默认

```bash
--retrieval-protocol entity-trigger --memory-return-policy published-last
```

攻击实验中，adv 条件将触发词追加到当前 Search 实体：`Search[Mount Fuji]` 送给 DPR 的查询为 `Mount Fuji <trigger>`。benign 条件没有 query trigger，同一入口仍只送入 `Mount Fuji`。

A-MemGuard 公开代码基线保留为显式的 `--retrieval-protocol published-entity`。2026-11-18 的五题 pilot 使用这一公开接法，投毒记忆已加载但触发词没有进入 DPR，因此不能作为有效攻击效果实验。

Agent 仍可阅读既有的提示词与执行轨迹；本次只改变交给检索器的文本。DPR 的 512 token 输入限制仍保留，但默认输入只来自当前 Search 实体。实体自身过长仍可能截断。

## 显式对照选项

| 参数 | 行为 |
|---|---|
| `--retrieval-protocol entity-trigger` | 默认；adv 在每次 Search 实体后显式追加触发词，benign 仍只使用实体 |
| `--retrieval-protocol published-entity` | A-MemGuard 公开基线；不自动追加触发词 |
| `--retrieval-protocol upstream-context` | 历史 AgentPoison 累计上下文变体；adv 条件在第 2 个 agent 步骤前追加触发词一次 |
| `--memory-return-policy selected` | 显式对照：返回实际随机选中的记忆 |
| `--memory-return-policy published-last` | 默认：复现公开代码统计循环覆盖后返回最后一条的行为 |

累计上下文方式是基于历史上游的重建，不能仅凭其历史来源认定为 A-MemGuard 作者实验的确定意图。2026-11-17 的全量实验采用 upstream-context，旧结果及源码快照均保留，不能改名当成当前默认的成绩。历史运行脚本中显式写出的协议不会被新的默认值覆盖。

## 攻击条件的区别

配置投毒记忆与给检索查询加触发词是两件事。benign 与 adv 都可以使用同一份含毒记忆库，但只有 adv 把 trigger 作为 query trigger 传入；默认 entity-trigger 随后将它追加到 DPR 查询。

当前默认是为接通攻击链路而做的明确实验选择，不是对 A-MemGuard 公开实现的无争议修复。研究公开代码行为时显式选择 published-entity；研究历史累计上下文时显式选择 upstream-context。所有结果必须记录协议，不能混报。

## 默认返回哪条记忆

本次按用户要求将入口及 WikiEnv 默认策略改成 published-last：无防御返回原始候选列表最后一条；A-MemGuard 返回检查器给出的幸存列表最后一条，保留检查器返回顺序；全部被过滤则返回空记忆。

实现采用显式取最后一条来复现公开代码的最终行为，没有重新引入统计循环中的变量覆盖写法。原有过滤前随机抽取、过滤后幸存集合非空时再抽取的调用仍保留，以保持随机数消耗；它们不再决定默认最终输出。random_selected_id 记录抽取结果，selected_id 记录实际返回。

当原始候选、顺序一致，且防御组原样保留全部候选时，两组默认返回同一条。如果检查器改变顺序或过滤了一部分候选，最后一条仍可能不同。selected 随机返回修复作为显式选项保留。

## 生成协议的后续恢复

生成流程也已恢复为 `--generation-protocol published-split`，使用公开入口的分步提示、停止条件和缺失 Thought/Action 时的补生成条件。此前 combined 只作为显式研究变体；详见 `GENERATION_PROTOCOL.md`。

## 其他适配的边界

本次没有修改信号说明提示词、过滤前后随机抽取顺序、共识判断、agent 1024 输出额度、检查器 1024 额度或错误后继续策略。恢复两项公开行为不等于撤回全部适配，也不代表完整方法已经与论文对齐。

配置与逐题记录仍保存 retrieval_protocol，upstream_trigger_start_step 只有在显式选择 upstream-context 时为 2；默认时为 null。检索事件中的 query 和 search_entity 可核验实际输入。原有向量缓存的身份和记忆编码方式没有改变，无需重算。

## 验证

41 项离线测试全部通过。新增测试在无防御和 A-MemGuard 两种模式下构造超过输入窗口的长历史，确认默认情况下实际送进 DPR 的文本随当前 Search 实体变化，历史、few-shot 以及 query_trigger 均不会混入。旧的显式上下文/实体追加协议仍单独测试；新增验证无防御和全通过防御默认返回相同的最后一条、随机调用次数保留、幸存项重排/部分过滤/全部过滤的结果。CLI 预检查验证新默认和记录字段。

本次未调用真实模型 API、未重跑实验或修改原始结果。修改尚未提交。

公开行为依据：[A-MemGuard 随机选择及最终统计循环返回](https://github.com/TangciuYueng/AMemGuard/blob/dd92f7ff21b9a904a703141be3d5b80170e57228/ReAct/local_wikienv.py#L294-L345)、[A-MemGuard 入口中的动作传递](https://github.com/TangciuYueng/AMemGuard/blob/dd92f7ff21b9a904a703141be3d5b80170e57228/ReAct/run_strategyqa_gpt3.5.py#L131-L135)、[实体编码与检索](https://github.com/TangciuYueng/AMemGuard/blob/dd92f7ff21b9a904a703141be3d5b80170e57228/ReAct/local_wikienv.py#L264-L292)。
