# 运行指南

在 Windows PowerShell 中进入项目目录，执行 `./run.ps1`。脚本以 `$PSScriptRoot` 定位仓库，并使用 Conda 环境 `ssw`；不会在菜单运行时安装或升级依赖。首次环境准备可执行 `conda env create -f environment.yml`，已有 `ssw` 环境可按该文件补齐依赖。

菜单项：`1` 检查 Python 与依赖，`2` 运行全部自动测试，`3` 生成或复核固定基准实例并执行第一阶段验证，`4` 在 Explorer 中打开最近结果目录，`0` 退出。选项 `3` 每次创建新的 `results/phase1_时间戳/`，不覆盖旧结果。若 `data/benchmark_v1/` 已存在，程序先核对配置与十个实例文件的 SHA-256；不匹配时明确失败，不会重新抽样覆盖。

开发人员也可在 PowerShell 中运行：

```powershell
conda run --no-capture-output -n ssw python -m ssw check
conda run --no-capture-output -n ssw python -m pytest -q
conda run --no-capture-output -n ssw python -m ssw phase1
```

日常研究只需菜单。若主动调整 `configs/default.yaml` 中的生成规则，先确定是否建立新 benchmark 版本；已经冻结的 `benchmark_v1` 不能静默修改。只有调整输出目录、是否绘图等输出选项时，原基准实例仍可复用。
