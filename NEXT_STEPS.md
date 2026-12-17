# NEXT_STEPS — 本地跑数待做清单

对应仓库提交 `78dfbe4`。所有命令在仓库根目录执行（PowerShell）。

## 0. 输入

把 `scrimmage4_link_dataset.pickle`（574,141,786 字节）放到：

```
data_raw\scrimmage4_link_dataset.pickle
```

或在运行时指定：

```powershell
.\run_local.ps1 -Stage smoke1 -DataPath "D:\data\scrimmage4_link_dataset.pickle"
```

数据来源与校验见 `LOCAL_RUN_WINDOWS.md`。脚本会自动计算 SHA-256 并写入 `run_manifest.json`。

## 1. 阶段总览

| 阶段 | 内容 | 模型 | 预计时长（CPU） | 通过标准 |
|---|---|---|---|---|
| 1 `smoke1` | 1 轮 × 2 batch，只跑主实验 5 个算法 | CNN2DSmall | 约 5–8 分钟 | 进程退出码 0；`results\...\main.json` 存在；日志无 Traceback |
| 2 `smoke6` | 6 轮 × 2 batch，主实验 + 4 个消融变体 | CNN2DSmall | 约 40 分钟 | 退出码 0；`main.json` 与 `ablation.json` 都存在；日志出现 `Migration round 2/4/6` 与 `CTME triggers>=1` |
| 3 `seed1` | 1 个种子（42）× 30 轮，主实验 + 消融 | CPU: CNN2DSmall；GPU: CNN2D | Small 约 13 h；CNN2D 约 43 h | 退出码 0；`summary.csv` 有 5 算法 + 4 变体；`failed_seeds` 为空 |
| 4 `seed3` | 3 个种子（42/43/44）× 30 轮，主实验 + 消融 | 同上 | Small 约 58 h；CNN2D 约 194 h | 同上，且 `n=3`、`std` 非空 |

> 时长来自真实数据实测外推（50 client、2 local epoch、完整 epoch、含每轮验证）。
> 收敛判据可能在 30 轮前停止，实际可能缩短 30–50%。
> 1 轮时迁移（每 2 轮）和 CTME（每 5 轮）都不会触发，所以阶段 1 只验证数据与训练/评估链路。

## 2. 阶段 1：环境 + 1 轮冒烟

```powershell
.\run_local.ps1 -Stage smoke1
```

指定模型/输出目录：

```powershell
.\run_local.ps1 -Stage smoke1 -Model CNN2DSmall -OutDir .\runs\smoke1
```

通过标准：

- 退出码 0；
- `runs\<时间戳>\results\smoke1\seed_42\main.json` 存在，含 `CNN2D/FL/SL/HFL/ST-SL` 五项；
- `runs\<时间戳>\logs\smoke1_*.log` 中没有 `Traceback`、`Error`；
- `run_manifest.json` 里 `data.sha256` 非空、`steps[0].exit_code = 0`。

失败时保留：整个 `logs\` 与 `run_manifest.json`（脚本失败也会自动打包 `return_bundle_*.zip`）。

## 3. 阶段 2：6 轮冒烟（覆盖迁移与 CTME）

```powershell
.\run_local.ps1 -Stage smoke6
```

- 迁移在第 2/4/6 轮发生（每方向 1 个 client）；
- CTME 在第 5 轮触发一次（interval=5），Full 变体日志中应出现 `CTME triggers=1`。

通过标准：

- `main.json` 与 `ablation.json` 均存在；
- 日志中出现 `Migration round` 至少 3 次；
- `ablation.json` 中 `ST-SL (Full)` 的 `ctme_stats.trigger_count >= 1`；
- 四个变体键名齐全：`ST-SL (Full)`、`ST-SL w/o CTME`、`ST-SL w/o Tree`、`ST-SL w/o Migration Handling`。

## 4. 阶段 3：单种子 30 轮

```powershell
.\run_local.ps1 -Stage seed1 -Model auto
```

- `auto`：有 CUDA 用 `CNN2D`，否则用 `CNN2DSmall`；
- 强制 CPU 模型：`-Model CNN2DSmall`；
- 输出：`runs\<时间戳>\results\seed1\seed_42\`、`summary.csv`、`summary.json`。

通过标准：

- `summary.json` 的 `seeds_completed_main = [42]`、`seeds_completed_ablation = [42]`、`failed_seeds = []`；
- `summary.csv` 覆盖主实验 5 项与消融 4 项；
- 日志无 Traceback。

失败时保留：该阶段的 `*.log`、`summary.*`、`seed_42\main.json`（若已生成）、`run_manifest.json`。

## 5. 阶段 4：3 个种子 30 轮

```powershell
.\run_local.ps1 -Stage seed3 -Model auto
```

- 需要 GPU；CPU 上 `CNN2D` 约 8 天，不建议；
- 三个种子各自独立子进程、独立数据快照。

通过标准：

- `seeds_completed_main = [42, 43, 44]`，`seeds_completed_ablation` 同样为三个；
- `failed_seeds = []`；
- `summary.csv` 中 `n = 3`，`std` 列有非零值。

## 6. 一键全流程

```powershell
.\run_local.ps1 -Stage all -Model auto
```

等价于 `smoke1 → smoke6 → seed3`（`seed3` 已包含种子 42，不重复跑 `seed1`）。
建议先单独跑 `smoke1`、`smoke6`，确认无误后再执行 `all`。

## 7. 日志与回传包

每次运行目录结构：

```
runs\run_<timestamp>\
  logs\
    environment.log
    smoke1_<时间>.log
    ...
  results\
    smoke1\seed_42\main.json
    smoke6\seed_42\{main,ablation}.json
    seed3\seed_42\...
    seed3\summary.csv
    seed3\summary.json
  run_manifest.json
  return_bundle_<timestamp>.zip
```

脚本结束（成功或失败）都会自动生成：

```
return_bundle_<timestamp>.zip
```

内含 `results\`、`logs\`、`run_manifest.json`。把该 zip 发回即可；不需要单独整理日志。

`run_manifest.json` 记录：git commit/branch、Python 与 torch 版本、CUDA/GPU 名称、数据路径/大小/SHA-256、每条命令及其开始/结束时间、耗时、退出码、日志路径、最终状态。

## 8. 失败时优先检查

1. `logs\environment.log`：Python/torch/GPU 探测是否成功；
2. `run_manifest.json` 的 `steps[].exit_code` 与 `error`；
3. 数据路径是否含中文/空格；`data.size_bytes` 是否等于 `574141786`；
4. 内存是否 ≥ 16 GB（消融阶段会同时存在两个 loader）；
5. GPU 机器上 `torch.cuda.is_available()` 是否为 `True`；
6. 若报 `ModuleNotFoundError`，确认已激活 venv 且 `pip install -r requirements.txt` 完成。

## 9. 注意

- 不要修改 `--legacy_behavior`（默认关闭），否则会回到旧口径，结果不能与新口径混用。
- `smoke1/smoke6` 使用 `--max_batches 2`，数值没有比较意义，只看链路是否通。
- 正式结果以 `seed1/seed3` 的 `summary.csv/json` 为准；论文表格从 `summary.json` 取值。
- 完整 30 轮不要在云端沙箱跑（会超时）；本清单面向本地 Windows/GPU 机器。
