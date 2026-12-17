# Windows 本地运行说明（提交 78dfbe4）

本说明对应仓库提交 `78dfbe4`（`ST-SL_78dfbe4.zip`）。数据与历史结果不在压缩包内。

## 1. 环境

- Windows 10/11，64 位
- Python 3.10–3.12（建议 3.11；torch 2.x 均有 wheel）
- 内存 ≥ 16 GB（574 MB 的 pickle 载入后会占 2–3 GB），磁盘预留 ≥ 5 GB
- 可选 NVIDIA GPU（强烈建议；CPU 全量运行时间见第 5 节）

## 2. 安装

```powershell
cd D:\path\to\ST-SL
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

若使用 NVIDIA GPU（以 CUDA 12.1 为例，按显卡驱动选择）：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

CPU 版 torch 直接由 `requirements.txt` 安装即可（默认 CPU wheel）。

## 3. 数据

需要的文件：`scrimmage4_link_dataset.pickle`，官方大小 **574,141,786 字节（547.5 MB）**。

- 官方仓库：https://github.com/amahdeej/sc2-frame-error
- 注意：该 README 里的两个 Box 镜像文件名是**互换**的。实测
  `https://app.box.com/s/sqyvrapww6z5ydg0rrx7tjszs32bhndx` 返回的才是
  `scrimmage4_link_dataset.pickle`（547.5 MB）；标为 Scrimmage 4 的那个镜像实际是 Scrimmage 5（979.7 MB）。
- SharePoint 短链在未登录/非匿名分享时会跳转 `login.microsoftonline.com`，无法直接下载；需要分享者改为“任何人可下载”的链接，或使用上面的镜像。

格式（与 `data/sc2_data_loader.py` 一致）：`list[tuple[features, labels]]`，
每个 link 一个 tuple；features 形状 `(帧数, 20)`（snr, mcs, centerFreq, bandwidth, psd×16），
labels 为 0/1；loader 只保留帧数 ≥ 10000 的 link。

### 设置路径

PowerShell：

```powershell
$env:SC2_DATA_PATH = "D:\data\scrimmage4_link_dataset.pickle"
```

cmd：

```bat
set SC2_DATA_PATH=D:\data\scrimmage4_link_dataset.pickle
```

注意：Python 代码**不会自动读取**该环境变量，命令里要显式传入
`--sc2_data_path "$env:SC2_DATA_PATH"`（cmd 用 `%SC2_DATA_PATH%`）。

## 4. 运行命令

### 4.1 单变体冒烟（最快，约 10–15 分钟/轮，CPU）

```powershell
python -m experiments.run_stsl_full_only `
  --sc2_data_path "$env:SC2_DATA_PATH" `
  --num_rounds 1 --max_batches 2 --model CNN2DSmall `
  --output_dir results\smoke
```

### 4.2 主实验（5 个算法，单种子）

```powershell
python main.py --experiment 3.3.1 --data sc2 `
  --sc2_data_path "$env:SC2_DATA_PATH" `
  --seed 42 --model CNN2DSmall
```

### 4.3 消融（4 个变体，单种子）

```powershell
python -m experiments.ablation_study_sc2 `
  --sc2_data_path "$env:SC2_DATA_PATH" `
  --seed 42 --model CNN2DSmall
```

### 4.4 3 种子 30 轮全量（主实验 + 消融，mean±std）

```powershell
python run_experiments.py --data sc2 `
  --sc2_data_path "$env:SC2_DATA_PATH" `
  --seeds 42 43 44 --model CNN2DSmall `
  --num_rounds 30 --out_dir results\team_run
```

有 GPU 时把 `--model CNN2DSmall` 换成 `--model CNN2D`（论文目标模型）。
`run_sc2_experiments.sh` 是 bash 脚本；Windows 请直接用上面的 Python 命令，或在 Git Bash / WSL 中执行。

## 5. 预计时长（CPU，单机）

按 547.5 MB 数据、50 个 client、每 client 约 3.4 万训练帧、2 个 local epoch、完整 epoch 估算；
实测机器性能不同，误差约 ±15%。

| 配置 | 每轮（5 个算法） | 单种子主实验（30 轮） | 3 种子主实验 | 3 种子主实验+消融 |
|---|---|---|---|---|
| CNN2DSmall | ~64 min | ~32 h | ~96 h | ~7 天 |
| CNN2D | ~125 min | ~62 h | ~187 h | ~14 天 |

- 消融 4 个变体约为主实验的 4/5 时间。
- 收敛判据（F1≥0.5 连续 5 轮、方差<0.01）可能提前停止；若能提前到 18–20 轮，可省约 1/3。
- GPU 上预计快 5–10 倍，但未在目标机器实测，不能作为承诺。
- 因此建议：**CPU 上只做单种子/少量轮次验证；正式 3 种子请在 GPU 机器上跑**。

## 6. 输出位置

- `run_experiments.py`：`results\team_run\seed_{42,43,44}\main.json`、`ablation.json`，
  以及 `summary.csv`、`summary.json`（mean±std，含 `n`）。
- `main.py`：`results\section_3_3_1\scenario_A\`（表、图、history）。
- 消融脚本：`results\ablation_study_sc2\tables\` 与 `figures\`。
- `run_stsl_full_only`：`results\stsl_full_only\seed_<seed>\stsl_full_result.json`。

## 7. 常见问题

- **`FileNotFoundError` / `sc2_data_path` 为空**：确认命令里传了完整路径；路径含空格时保留引号。
- **`num_rounds` 太小**：收敛窗口固定 5 轮，`--num_rounds < 5` 不会触发提前停止，只用于冒烟。
- **内存不足**：关闭其他程序；loader 会一次性载入全部 link，16 GB 内存较稳妥。
- **`--legacy_behavior`**：复现旧语义（迁移改写 test、算法共享同一个 loader），不要与新口径结果混用。
- **复现历史表**：`--legacy_behavior --model CNN2DSmall`，但历史数字受当时 round 计数 bug 影响，只能近似。
- **数值与论文不同**：当前默认 `CNN2DSmall`、验证集选模型、test 只评一次，均与论文旧口径不同，属预期。
