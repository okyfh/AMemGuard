# CPU/API 环境

环境建立于 2026-11-16，针对 Python 3.9 / Linux x86_64 的 ReAct-StrategyQA、DPR 检索和通过 API 完成共识检查的路线。

## 使用

在服务器远程终端执行：

```bash
cd /home/yfh/AMemGuard
source .venv/bin/activate
python --version
python -m pip check
```

VS Code 解释器：`/home/yfh/AMemGuard/.venv/bin/python`。

## 版本与清单

- Python 3.9.25
- PyTorch 2.7.1+cpu（官方 CPU 构建）
- Transformers 4.53.3
- OpenAI SDK 1.101.0
- NumPy 1.26.4
- `requirements-cpu-api.in`：13 个直接依赖。
- `requirements-cpu-api.lock.txt`：57 个解析后的依赖，固定版本并包含分发包 SHA256。

除 PyTorch 改为 CPU 构建外，本次 57 个包的版本均沿用原仓库 requirements 中的对应版本。环境还保留建立 Python 环境时自带的 pip 23.0.1 和 setuptools 79.0.1。没有安装 NVIDIA/CUDA、triton、bitsandbytes、vLLM、AutoGen，以及音视频/界面等其他实验依赖；本环境不覆盖 EHRAgent 的全部依赖。

服务器此前访问外网不稳定，因此本次通过本机从 PyPI 和 PyTorch 官方分发源准备安装包，核对锁定文件中的 SHA256 后传到服务器，再次校验并离线安装。Gym 0.26.2 只有源代码分发包，使用现有 setuptools 在服务器上构建，未安装其可选环境组件。

本次使用的离线安装命令：

```bash
/home/yfh/.local/share/amemguard-tools/bin/uv pip install \
  --python /home/yfh/AMemGuard/.venv/bin/python \
  --offline --no-index \
  --find-links /home/yfh/.cache/amemguard-setup/cpu-api/packages \
  --require-hashes --no-build-isolation \
  -r /home/yfh/AMemGuard/requirements-cpu-api.lock.txt
```

网络正常时，也可以用同一 uv 命令去掉 `--offline`、`--no-index` 和 `--find-links` 三项，按锁定文件里的包索引安装。构建 Gym 时需要环境中现有的 setuptools；完整环境快照记录于缓存目录 `installed-environment.txt`。

## 验证结果与当前边界

- `python -m pip check`：通过。
- 核心第三方依赖及仓库 `consistency`、`wrappers` 模块导入：通过。
- CPU 张量矩阵计算与 NumPy 转换：通过。
- 随机初始化的小型 DPR 编码器前向计算：通过；未下载预训练权重。
- `torch.version.cuda is None`；未安装 NVIDIA/CUDA 包。
- 未发出模型 API 请求，未产生 API 费用。

依赖安装之后，已在 `reproduce/strategyqa` 分支完成 ReAct 的接口、按需导入、CPU 检索、触发词、模型输出解析及运行记录修复，并通过 11 项离线回归测试。后续已完成正式 DPR 权重准备、CPU 验证和 4 次真实 DeepSeek API 调用，详见 `ReAct/DPR_API_TEST.md`；正式 StrategyQA 对照实验仍待运行。详细运行步骤和实现差异见 `ReAct/CPU_API_RUN.md`。

原始 `requirements.txt` 保持原样；ReAct 代码的兼容性修复保留为开发分支上的未提交改动，EHRAgent 未改动。
