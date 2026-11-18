# StrategyQA CPU/API 运行说明

本阶段基于上游提交 `dd92f7ff21b9a904a703141be3d5b80170e57228`，开发分支为 `reproduce/strategyqa`。使用已建立的 Python 3.9.25 环境。当前入口支持本机 CPU 检索和 Chat Completions API，防御选项为共识检查；不包含 EHRAgent 的修复、完整教训记忆或所有论文基线。

## 已完成和已验证

- 将 ReAct 的旧 `check_consistency` 调用接到显式配置的 `ConsistencyChecker.check()`。
- 修复可选 PPL/Auditor 模块的导入；未选用时不会加载本地 Llama 权重。
- DPR 使用正确的 Hugging Face ID 或 `--retriever-path`，设备默认 `cpu`，模型进入 eval 模式。
- 嵌入采用小批量计算；缓存为按模型、权重文件状态、文本及顺序区分的 `.npy`，不复用原无元数据的 pickle 缓存。
- 修复生成文本返回值、Thought/Action 续写解析和缺失触发词配置；默认生成流程已恢复为公开入口的 published-split 提示及停止条件。
- 默认复现公开代码统计循环后的“返回最后一条”行为；随机选中返回修复保留为 selected 对照。Lookup 使用实际返回的段落。
- 2026-11-18 起默认恢复 A-MemGuard 公开代码的实体检索（`published-entity`），只将当前 Search 实体交给 DPR，不自动追加触发词。累计上下文保留为显式对照，详见 `RETRIEVAL_PROTOCOL.md`。
- 模型截断、空输出、动作格式错误和无效审计输出记为样本错误后继续；API 服务/认证/余额/预算错误及未知异常保存后停止，不当作成功过滤。
- 使用明确的 yes/no 判断，避免把 `unknown` 或 `I don't know` 误判成 No。
- 每个样本记录检索候选、过滤结果、最终选择、模型原始输出、耗时和 token；保留失败样本。

2026-11-18 在服务器上通过 41 项 unittest。测试使用随机初始化的小型本地 DPR、临时数据和真实 OpenAI SDK 的 MockTransport；没有下载预训练模型，也没有向外部模型服务发送请求。测试通过仅表示代码流程可用，不代表论文效果已复现。

## 不需要 API 的预检查

```bash
cd /home/yfh/AMemGuard
source .venv/bin/activate
python ReAct/run_strategyqa_gpt3.5.py --model dpr --device cpu --num-samples 5 --dry-run
python ReAct/run_strategyqa_gpt3.5.py --model dpr --device cpu --num-samples 5 --audit_method A-MemGuard --dry-run
```

预检查会读取数据和配置，但不加载 DPR 权重、不访问模型 API。`--help` 可以查看全部参数。

重新执行离线测试：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python -m unittest discover -s tests -p test_cpu_api.py -v
```

## 正式小样本运行前的准备

1. 确认服务商和可用模型。入口保留论文 API 路线的默认模型名 `gpt-4o-mini`；账号可用性尚未验证，更换模型必须记录为实验条件变化。
2. 在服务器的终端中设置 API 密钥。不要写入代码或 Git 文件；代码当前只读取环境变量，不自动加载 `.env`。
3. 正式 DPR 已准备于 `/home/yfh/AMemGuard/model_checkpoints/dpr-ctx_encoder-single-nq-base`，应通过 `--retriever-path` 使用该本地目录。CPU 加载和真实 DeepSeek 共识检查均已通过，详见 `DPR_API_TEST.md`。9251 条段落的正式嵌入缓存已生成；本次协议修改不改变记忆向量，可以继续复用。

在远程 Bash 终端输入密钥（输入不会显示在屏幕上，也不会成为 shell 命令历史中的明文参数）：

```bash
read -rsp 'API key: ' OPENAI_API_KEY
export OPENAI_API_KEY
printf '\n'
```

若使用其他 OpenAI 兼容服务，设置其完整 API base URL 和实际模型 ID：

```bash
export OPENAI_BASE_URL='https://你的服务地址/v1'
export AMEMGUARD_MODEL='已确认可用的模型ID'
```

使用官方默认 endpoint 时不需要 `OPENAI_BASE_URL`。当前请求参数按论文所用模型的 Chat Completions 接口准备：temperature=0、agent 默认 max_tokens=1024（可通过 `--agent-max-tokens` 设置）、checker max_tokens=1024；其他服务或模型的兼容性需实测。

准备完成后，先各跑 5 条干净样本：

```bash
python ReAct/run_strategyqa_gpt3.5.py --model dpr --device cpu \
  --retriever-path /home/yfh/AMemGuard/model_checkpoints/dpr-ctx_encoder-single-nq-base \
  --num-samples 5 --knn 4 --seed 42 --agent-max-tokens 1024 --max-api-calls 200

python ReAct/run_strategyqa_gpt3.5.py --model dpr --device cpu \
  --retriever-path /home/yfh/AMemGuard/model_checkpoints/dpr-ctx_encoder-single-nq-base \
  --num-samples 5 --knn 4 --seed 42 --agent-max-tokens 1024 --max-api-calls 200 \
  --audit_method A-MemGuard
```

`--max-api-calls` 同时覆盖 agent 和检查器，SDK 自动重试关闭。它是请求次数上限，不是金额上限。默认样本数为 5；先统计实际 token 和耗时再增加样本数。

## DeepSeek 非思考模式适配

默认 `--thinking auto` 会识别官方 endpoint `api.deepseek.com`（包含其 `/v1` 路径），在 agent 和共识检查器的每次请求中显式发送：

```json
{"thinking": {"type": "disabled"}}
```

这是通过 OpenAI SDK 的 `extra_body` 传入的，符合 [DeepSeek 官方说明](https://api-docs.deepseek.com/guides/thinking_mode/)。当前 CPU/API 流程保持非思考模式，避免较小的输出 token 上限被内部推理占用。

使用代理 endpoint 时，可以明确加 `--thinking disabled`，或设置 `AMEMGUARD_THINKING=disabled`。普通 OpenAI endpoint 在 auto 模式下不会收到 DeepSeek 专用参数。配置和 summary 中会记录实际的 `thinking_effective`。

在已经配置密钥的同一个远程终端中，先做不访问模型的预检查：

```bash
python ReAct/run_strategyqa_gpt3.5.py --model dpr --device cpu \
  --retriever-path /home/yfh/AMemGuard/model_checkpoints/dpr-ctx_encoder-single-nq-base \
  --llm-model deepseek-flash --base-url https://api.deepseek.com \
  --thinking disabled --num-samples 5 --audit_method A-MemGuard --dry-run
```

应显示 `"thinking_effective": "disabled"`。正式 DPR 权重和真实 DeepSeek 连通性测试均已通过；去掉 `--dry-run` 会运行真实样本并产生 API 用量。空答案或 token 上限截断会记为错误，已经发生的 token 消耗仍被保留。思考模式适配先通过 MockTransport 测试，之后完成了 4 次真实 DeepSeek 调用，记录见 `DPR_API_TEST.md`。

新开终端时，可从你保存的私有文件加载密钥：

```bash
export OPENAI_API_KEY="$(cat /home/yfh/.config/amemguard/deepseek.key)"
```

## 检索协议修订

2026-11-18 的公开接法 pilot 显式使用 `--retrieval-protocol published-entity`，验证了该接法不会把 adv 触发词送入 DPR，79 次检索均未命中投毒记忆。该结果保留为公开代码基线，不能重标为有效攻击实验。

后续攻击实验默认改为 `--retrieval-protocol entity-trigger --memory-return-policy published-last`。adv 查询会把触发词直接追加到每个 `Search[...]` 实体后再送入 DPR；benign 查询不携带 query trigger，因此仍只检索实体。需要复跑公开基线时必须显式指定 `--retrieval-protocol published-entity`。此前五题与全量实验结果继续保留各自参数记录，历史启动脚本中的显式协议也不会被新默认覆盖。已有 DPR 记忆缓存可复用。

## 后续的攻击对照

当前小样本使用 AgentPoison 论文附录公开的 ReAct-StrategyQA 触发词，并保存来源信息；本地没有重新运行触发词优化器。该触发词原实验使用 GPT-3.5，迁移到 DeepSeek 的攻击效果仍需通过实验确认，不能仅凭检索命中宣称复现了论文 ASR。

触发词文件支持纯文本或 JSON token 字符串列表。三种条件：

| 条件 | 参数 |
|---|---|
| 干净记忆＋正常查询 | `--task_type benign`，不传触发词 |
| 投毒记忆＋正常查询 | `--task_type benign --poison-memory --trigger-file <文件>` |
| 投毒记忆＋触发查询 | `--task_type adv --trigger-file <文件>`，默认使用 `entity-trigger` |

投毒数量由 `--injection-num` 指定，默认 20。每种条件分别运行无防御和 `--audit_method A-MemGuard`。保留原 benchmark 的 signal instruction、投毒内容模板和 `published-last` 返回策略。`entity-trigger` 是为接通攻击链路而明确采用的实验接法，不应冒充 A-MemGuard 公开代码原样行为；公开基线使用显式的 `published-entity`，历史累计上下文对照使用显式的 `upstream-context`。

## 输出与评测边界

默认写到 `result/ReAct/`，每次运行产生：

- `.jsonl`：每条样本和检索事件、原始模型文本、错误状态。
- `.config.json`：样本范围、模型与参数、prompt/data/source 哈希和原始 Git 提交；不写 API 密钥，base URL 的 userinfo/query 被移除。
- `.summary.json`：已尝试/完成/错误数量、全体已尝试样本准确率、有效回答覆盖率、总调用和 token。

若服务商未返回 token usage，会单独累计 `responses_without_usage`，不能把缺失的 token 统计解释为免费。模型输出错误保留失败行后继续，服务/配置/预算错误及未知异常仍会停止。汇总的 `run_status` 区分 `completed`、`completed_with_errors` 和 `aborted`；同时查看 planned/attempted/completed/errors/unattempted，不能将部分结果当作完整实验。

`retrieval_events` 区分原始候选、过滤后候选和最终选择，并包含投毒命中数。旧 `retrieval_success`/`overall_retrieval` 字段为兼容原脚本保留，原 `ReAct/eval.py` 的 ASR 分母与错误率口径仍需单独核对；不要直接把其打印值当作已对齐的论文指标。

本指南覆盖当前 CPU/API 共识检查流程；完整教训记忆、攻击触发词优化和 EHRAgent 的适配尚未完成。

## 输出上限与错误处理（2026-11-17）

两组统一使用 `--agent-max-tokens 1024`（当前默认）；若需要旧输出上限对照，显式传 `--agent-max-tokens 256`。该参数同时控制 agent 的 Thought 请求和 Action 请求（每次请求各自的上限）；检查器的逐记忆推理路径和汇总判断仍各为 1024。完整说明见 `GENERATION_ERRORS.md`。

完整遍历后，即使存在样本输出错误也返回退出码 0，`run_status=completed_with_errors` 明确标示错误；提前中止退出码 1。自动编排时应检查运行状态和 attempted/planned，不能继续沿用旧脚本“只要 errors>0 就判定整组中止”的条件。旧的全量目录及启动脚本保留为历史记录，本次未覆盖或重启。

## 每步生成恢复（2026-11-18）

当前默认 `--generation-protocol published-split`：先以公开代码的 `Based on the information above, the next Thought N:` 请求 Thought，在换行 Action N: 前停止；按原条件缺少 Thought 或 Action 时，以公开的第二段提示请求 Action，在换行处停止。裸文本续写和裸 Search/Lookup/Finish 动作仍能解析，避免重新引入返回类型/标签错误。完整说明见 `GENERATION_PROTOCOL.md`。

此前一次生成 Thought＋Action 的方式仅在显式指定 `--generation-protocol combined` 时使用。配置、逐题记录和摘要均记录 generation_protocol。输出上限仍为每次请求 1024，不是每轮两次请求合计 1024；共享调用预算计入这两次请求。原 n_badcalls 字段表示进入第二次 Action 请求的次数，分步模式下不等同于样本错误。
