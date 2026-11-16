# 正式 DPR 与 DeepSeek 连通性测试

测试日期：2026-11-16（北京时间）。服务器：10.176.56.233，代码分支：`reproduce/strategyqa`。

## 结果

正式 DPR 已下载、校验并成功在 CPU 加载。DeepSeek 的最小请求和共识检查均通过。本轮共 **4 次真实 API 请求**，合计 **826 个输入 token、203 个输出 token**，失败请求数为 0，所有请求均关闭思考模式。

这是使用公开简单事实完成的连通性与流程验证；正式 StrategyQA 防御对照实验仍待运行。

## 模型

- 官方模型：[facebook/dpr-ctx_encoder-single-nq-base](https://huggingface.co/facebook/dpr-ctx_encoder-single-nq-base)。
- 固定提交：`bb21a3c2b1656d60c6a8e920283bc40dabddadb8`。
- 服务器路径：`/home/yfh/AMemGuard/model_checkpoints/dpr-ctx_encoder-single-nq-base`。
- 模型及配置文件合计约 439 MB；只下载 PyTorch 所需文件。
- 权重 SHA256：`6bdbc3d97c037c6f1c5ab2d0c4e6f0f315ebcf2c539d1bad63fb2bf26af87ae7`。
- 模型目录中的 `DOWNLOAD_MANIFEST.json` 和 `SHA256SUMS` 保存版本及文件校验信息。下载后在服务器再次验证，权重与官方 LFS 校验值一致。
- `model_checkpoints/` 已由现有 Git 配置忽略。

CPU 前向计算得到 4×768 的有限向量，代表一个查询和三条测试记忆。查询为常压下纯水的凝固温度；两条相关记忆的余弦相似度约为 0.9020、0.8871，地球绕太阳的无关记忆约为 0.5715，前两条被正确检索出来。

加载时出现两项 BERT pooler 参数未使用的提示。已核对安装版本源码：DPR 编码器明确使用 `add_pooling_layer=False`，因此这两项不参与 DPR 前向计算；DPR 所需参数没有缺失或尺寸不匹配。

## API 验证

使用官方 endpoint `https://api.deepseek.com`，请求模型 `deepseek-flash`，显式发送 `thinking.type=disabled`。

| 验证 | 请求数 | 输入 token | 输出 token | 结果 |
|---|---:|---:|---:|---|
| 最小请求，要求回复 OK | 1 | 9 | 1 | 返回 OK，约 1 秒 |
| 两条检索记忆生成路径＋JSON 共识判断 | 3 | 817 | 202 | 两条均判为一致，JSON 可解析 |

共识验证每个请求的输出上限设为 256 token，最多请求三次，SDK 自动重试关闭。该测试未运行全量嵌入、攻击优化或任何论文性能评测。密钥未写入报告、模型目录或 Git 文件。

原始共识测试记录保存在服务器 `result/connectivity/dpr-deepseek-smoke.json`；四次调用的合并记录保存在同目录 `validation-summary.json`。

## 下一步的运行入口

在已配置密钥的远程终端中：

```bash
cd /home/yfh/AMemGuard
source .venv/bin/activate
python ReAct/run_strategyqa_gpt3.5.py --model dpr --device cpu \
  --retriever-path /home/yfh/AMemGuard/model_checkpoints/dpr-ctx_encoder-single-nq-base \
  --llm-model deepseek-flash --base-url https://api.deepseek.com \
  --thinking disabled --num-samples 5 --knn 4 --max-api-calls 100 \
  --audit_method A-MemGuard --dry-run
```

`--dry-run` 只做预检查。去掉它会建立正式语料的嵌入缓存并调用计费 API，启动五条真实样本实验。无防御条件去掉 `--audit_method A-MemGuard`；两组使用相同样本和种子。
