# 双输入整合探索

从[中文草稿](index.html)开始读。这里长期维护问题、预测、对照和证据。早期的[研究盘点](notes/xor_research_inventory_cn.md)、[组合选题](notes/xor_research_combinations_cn.md)和[论文提纲](notes/dual_input_paper_outline_cn.md)留在 `notes/`，供追溯。新工作放在 `exploration/`，已发表页面、原始数据和权重保留原位。

| 路线与参数说明 | 问题 | 作业调用的 Python 模块 |
| --- | --- | --- |
| [existing](existing/README.md) | 分解、互换已学函数，哪些输入需要选择性计算？ | `exploration.existing.pilot` |
| [synthetic](synthetic/README.md) | 单元和网络怎样分工？信息在哪里压缩？单元间的差异何时有用？ | `exploration.synthetic.pilot` |
| [neural](neural/README.md) | Steinmetz、Franke 和 Ding 覆盖哪些条件？还有什么要问 Andreas？ | `exploration.neural.coverage`（仅 Steinmetz 单场次） |

**2026-12-25 交接**：上轮没有提交新作业。本轮 Mind SSH 连接超时，未执行 `squeue`，实时队列未知。以下是操作说明，尚未运行或验证。未联系研究者。

## 在 Mind 手动提交

本机只编辑、静态审阅和取回结果。测试、验证、训练都要走 Slurm，登录节点不运行项目代码。先核对队列和远端工作副本。历史路径为 `/home/yizhouc3/xor` 和隔离副本 `/home/yizhouc3/xor-codex-audit`，见[项目记录](../PROJECT_STATUS.md)。确认当前副本包含所需文件，保留已有修改。以下命令都从所选仓库根目录执行。

```sh
squeue -u yizhouc3
mkdir -p exploration/runs/logs
```

Slurm 会在脚本启动前打开日志。先建好上述目录，再按需选一条命令。前两路用 `--smoke` 做小规模 CPU 试运行，只检查流程。

- `existing`：确认远端有 `data/MNIST/` 和[代码中列出的两个检查点](existing/pilot.py)（种子 42、44）。`exp/` 下的权重不随 Git 同步。数据在其他位置时可追加 `--data <包含 MNIST 的目录>`。
- `synthetic`：现场生成小样本，无需外部数据。
- `neural`：把 `session_dir` 设为已解压的官方 Steinmetz 单场次目录。缺数据就暂停。

```sh
sbatch exploration/pilot.sbatch existing --smoke
sbatch exploration/pilot.sbatch synthetic --smoke
sbatch exploration/pilot.sbatch neural --session-dir "${session_dir:?请先指定单场次目录}"
```

[作业入口](pilot.sbatch)使用 `cpu` 分区、2 个 CPU 核、8 GiB 内存、30 分钟，加载 `anaconda3-2023.03` 和 conda 环境 `xor`。每次只运行一个模块。按各路说明追加参数；输入路径相对仓库根目录或使用绝对路径。只读已有数据和可信检查点，禁止隐式下载。不要传入凭据。

脚本从仓库根目录执行 `python -B -u -m <模块> <参数> --out-dir <结果目录>`。输出目录由脚本指定。日志在 `exploration/runs/logs/<jobId>.log`，结果和新检查点（如有）在 `exploration/runs/<jobId>/results/`，临时文件和缓存在同一作业的 `tmp/`、`cache/`。已有作业目录会使脚本退出。整个 `runs/` 不进 Git。

## 监控与取回

记录 `sbatch` 返回的作业号，设为 `job_id`。每分钟检查一次队列和日志；作业离开队列后用 `sacct` 核对状态与退出码。长任务沿用已有 Bark 机制：启动时通知预计耗时，预计完成时间偏移超过 2 分钟时更新，出错或完成时立即通知。脚本不发送通知，也不提交后续任务。

```sh
squeue -j "${job_id:?请先指定作业号}"
tail -n 20 "exploration/runs/logs/${job_id:?}.log"
sacct -j "${job_id:?}" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

完成后从本地仓库根目录取回结果、检查点和日志。将 `mind_root` 设为提交时的远端仓库绝对路径，`job_id` 设为同一作业号。只取该次作业，不覆盖已有文件。

```sh
mkdir -p "exploration/runs/${job_id:?}/results" exploration/runs/logs
rsync -a --ignore-existing "yizhouc3@mind.cs.cmu.edu:${mind_root:?}/exploration/runs/${job_id:?}/results/" "exploration/runs/${job_id:?}/results/"
rsync -a --ignore-existing "yizhouc3@mind.cs.cmu.edu:${mind_root:?}/exploration/runs/logs/${job_id:?}.log" exploration/runs/logs/
```

对照各路说明核对 `results/`：已有权重应有 `existing.json`；合成任务应有 `raw.json`、`grouped.json` 和 `checkpoints/` 中对应的权重；单场次覆盖应有 `coverage.json`。作业失败时先取日志，保留不完整的输出供排查。

## 维护约定

- 讨论、代码或任务状态有变化时，同步更新 [PROJECT_STATUS.md](../PROJECT_STATUS.md) 顶部。提交时写明作业号、参数、输入、目的和状态。失败、取代或归档也要记录。
- 有实验结果时，同步更新项目状态、[中文结果](../RESULTS_CN.md)和[英文结果](../RESULTS_EN.md)。中文记录正负结果和疑点；英文只收录稳定的正面结果和有意义的负面结果。两份都注明配置或运行目录，试运行不算实验结论。
- 持续更新 [index.html](index.html)，区分假设、待验证预测和已有证据。只引用可追溯的汇总，保留各路说明中的复现步骤。
