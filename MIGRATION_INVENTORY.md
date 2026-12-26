# 第一阶段重构前盘点

- 盘点仓库：`C:\Users\HPK\Desktop\ssw`，远端 `https://github.com/hpkun/ssw.git`。
- 本地 `main` 与远端 `main` 均为 `c9afb1730d6d9c0f789193bd76215555ae261f0e`；盘点时 `git status --short` 为空，无未同步本地改动。
- 旧活动文件：`src/ssw/` 25 个、`data/` 2 个、`docs/` 5 个、`examples/` 1 个、`scripts/` 4 个、`tests/` 13 个。
- 旧实验结果：`outputs/` 中 141 个受 Git 跟踪文件，覆盖旧 pilot、preflight 和 formal 目录。它们属于旧动态重构评价模型，不进入新基准实例集。
- 将替换上述活动目录；根目录的 `README.md`、`AGENTS.md`、`pyproject.toml`、`environment.yml`、`.gitignore` 保留文件名并更新内容。历史版本仍可通过 Git 提交 `c9afb17` 查阅。
- 方案正文引用的数学模型文档未作为独立文件附上；本次严格按所附实施方案第 3 节的公式、规模、范围和约束实现。
