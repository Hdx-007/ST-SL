# ST-SL: Spatiotemporal Swarm Learning for Dynamic Spectrum Access

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the implementation and experimental validation of the ST-SL (Spatiotemporal Swarm Learning) architecture for dynamic spectrum access in edge computing environments.

> **Repository**: `https://github.com/Hdx-007/ST-SL`  
> The paper is currently under review; this repository shares the implementation and reproducible experiments for the released sections.

## 📄 Paper Reference

**ST-SL: A Spatiotemporal Swarm Learning Architecture for Dynamic Spectrum Access in Edge Computing**

## 🎯 Key Features

- **Dynamic Tree Hierarchy**: Adaptive client organization based on spatiotemporal characteristics
- **CTME (Cross-Temporal Model Ensemble)**: Cross-cycle model-group selection for long-term efficiency
- **Migration Handling**: Robust performance under client mobility
- **Time-Series Prediction**: 60-second window for spectrum state prediction
- **Real Dataset Support**: DARPA SC2 dataset integration

## 📁 Project Structure

```
stsl_experiment/
├── algorithms/              # Core algorithm implementations
│   ├── base_algorithm.py    # Base class for all algorithms
│   ├── fl/                  # Federated Learning (FedAvg)
│   │   └── fedavg.py
│   ├── sl/                  # Swarm Learning (P2P all-to-all)
│   │   └── swarm_learning.py
│   ├── hfl/                 # Hierarchical Federated Learning
│   │   └── hierarchical_fl.py
│   └── stsl/                # ST-SL with Dynamic Tree and CTME
│       ├── stsl_algorithm.py
│       ├── dynamic_tree.py
│       ├── ctme.py
│       └── stsl_ablation.py
├── data/                    # Data loading and generation
│   ├── sc2_data_loader.py   # DARPA SC2 dataset loader
│   ├── synthetic_generator.py
│   └── feature_types.py
├── models/                  # Neural network models
│   └── cnn2d.py             # CNN2D for spectrum prediction
├── experiments/             # Experiment scripts
│   ├── section_3_3_1.py     # Cross-region generalization (Section 3.3.1)
│   ├── section_3_3_2.py     # Cross-period generalization (Section 3.3.2)
│   └── ablation_study_sc2.py # Ablation study on SC2 dataset
├── configs/                 # Configuration files
│   ├── experiment_config.py
│   └── data_config.py
├── evaluation/              # Evaluation metrics and analysis
│   ├── metrics.py
│   └── analyzer.py
├── results/                 # Experimental results
│   ├── section_3_3_1_sc2/   # Main experiment results
│   └── ablation_study_sc2/  # Ablation study results
├── main.py                  # Main entry point
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## 🔬 Experimental Protocol (team-approved)

- **Data split**: each client's train split is cut chronologically, the last **20% becomes validation**. Model selection, SL leader election and all `best_*` metrics use validation; **test is evaluated once at the end**.
- **Seeds**: `42 / 43 / 44`, each seed runs in its own process with its own data snapshot; results are reported as **mean ± std** (`run_experiments.py`).
- **Migration**: every 2 rounds, **1 client per direction** (A→B and B→A); A→B uses Community B statistics, B→A uses Community A statistics. Test features are not rewritten.
- **Convergence**: stop when validation F1 ≥ 0.5 for 5 consecutive rounds with variance < 0.01; maximum 30 rounds. The stopping round is recorded as `convergence_round`.
- **Model**: the target is the unified `CNN2D`, but the sandbox CPU feasibility test measured ~13.5 ms/batch for `CNN2D` (2.11 MB, 553k params) vs ~7.1 ms/batch for `CNN2DSmall` (1.19 MB, 312k params). With full epochs, 50 clients, 30 rounds, 5 algorithms and 3 seeds, `CNN2D` needs ~35.5 h (main only) versus ~18.2 h for `CNN2DSmall`. The default is therefore **`CNN2DSmall`** for the CPU run; switch to `--model CNN2D` on a GPU or when longer CPU time is acceptable. This default is a practical fallback, not a change to the paper's model choice.
- **Local training**: full epoch by default; `--max_batches` sets an optional per-client batch cap.
- **Communication cost**: `2n` (FL), `n(n+1)` (SL), `4n` (HFL), `m(n+2)+2` (ST-SL, paper Section 3.3.1), multiplied by the **actual model size in bytes**. `m` is the number of inter-layer representatives, taken as the number of root branches (3 by default, configurable). CTME messages are not counted separately.

`--legacy_behavior` restores the old semantics (migration also rewrites test, algorithms/variants share one mutable loader, model `CNN2DSmall`) for reproducing the historical numbers below.

**Ablation switch semantics:** `ST-SL (Full)` runs with CTME **enabled**; the main Section 3.3.1 table runs ST-SL with CTME **disabled** (`enable_ctme=False`). `w/o Migration Handling` still performs the migration event (data and community are updated); only the exclusion/rebuild handling is removed. Do not compare the ablation Full number with the main ST-SL number directly.

### Historical results (legacy semantics, not comparable with the protocol above)

> **Model Note**: the historical Section 3.3.1 run used `CNN2DSmall` (dropout=0.3), a single seed (42), test-set rewriting during migration, and a shared loader between algorithms. Do not mix these numbers with the new protocol.

**Legacy configuration:** 50 clients (25/25), 30 rounds, 2 local epochs, 60-frame window, 2 clients migrated every 2 rounds, seed 42.

**Historical main results:**

| Algorithm   | Accuracy   | F1 Score   | Communication Cost (GB, old formula) |
| ----------- | ---------- | ---------- | ------------------------------------ |
| **ST-SL**   | **0.8070** | **0.7733** | 7.03                                 |
| FL (FedAvg) | 0.7599     | 0.7254     | 2.93                                 |
| HFL         | 0.7594     | 0.7273     | 5.86                                 |
| CNN2D       | 0.7202     | 0.6516     | 0.00                                 |
| SL (Swarm)  | 0.6445     | 0.5479     | 74.71                                |

**Historical ablation (test-set numbers, contaminated by run order):**

| Variant                | Accuracy | Note                                                    |
| ---------------------- | -------- | ------------------------------------------------------- |
| ST-SL (Full)           | 0.6897   | CTME actually enabled despite `enable_ctme=False`        |
| w/o CTME               | 0.7729   | ran after Full on already-migrated data                  |
| w/o Dynamic Tree       | 0.6445   | degenerates to flat weighted averaging (same as SL)      |
| w/o Migration Handling | 0.7046   | migration still rewrote data; only exclusion was removed |

These historical numbers must not be used as evidence for component contributions until they are regenerated under the protocol above.

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Hdx-007/ST-SL.git
cd ST-SL

# Install dependencies
pip install -r requirements.txt
```

### Run the full protocol (3 seeds, main + ablation)

```bash
python run_experiments.py \
  --data sc2 \
  --sc2_data_path /path/to/scrimmage4_link_dataset.pickle \
  --seeds 42 43 44 \
  --model CNN2DSmall \
  --out_dir results/team_run
```

This spawns one subprocess per seed, runs the 5 algorithms and the 4 ablation variants, and writes `results/team_run/seed_<seed>/{main,ablation}.json` plus `summary.csv` / `summary.json` with mean ± std.

Or, once the pickle is available:

```bash
./run_sc2_experiments.sh /path/to/scrimmage4_link_dataset.pickle CNN2DSmall results/team_run
```

Run a single seed:

```bash
python -m experiments.run_seed --seed 42 --data sc2 \
  --sc2_data_path /path/to/scrimmage4_link_dataset.pickle \
  --out_dir results/team_run
```

Run the main experiment directly:

```bash
python main.py --experiment 3.3.1 --data sc2 \
  --sc2_data_path /path/to/scrimmage4_link_dataset.pickle \
  --seed 42 --model CNN2DSmall
```

Run the ablation directly:

```bash
python -m experiments.ablation_study_sc2 \
  --sc2_data_path /path/to/scrimmage4_link_dataset.pickle \
  --seed 42 --model CNN2DSmall
```

To reproduce the historical tables:

```bash
python run_experiments.py --data sc2 \
  --sc2_data_path /path/to/scrimmage4_link_dataset.pickle \
  --legacy_behavior --model CNN2DSmall
```

By default, the code runs with synthetic data:

```bash
python main.py --experiment 3.3.1 --data synthetic
```

### Run Ablation Study

```bash
python experiments/ablation_study_sc2.py --sc2_data_path /path/to/scrimmage4_link_dataset.pickle
```

## ⚙️ Configuration

All experiments use fixed random seed (42) for reproducibility:

```python
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
```

**Default Parameters:**

- `local_epochs`: 2
- `learning_rate`: 0.01
- `batch_size`: 32
- `num_clients`: 50
- `time_window`: 60 (predict next 1 second from past 60 seconds)

## 📊 Dataset

### DARPA SC2 Dataset

The cross-region experiment (Section 3.3.1) uses the DARPA Spectrum Collaboration Challenge (SC2) dataset:

- **File used**: `scrimmage4_link_dataset.pickle`
- **Source repository**: [sc2-frame-error](https://github.com/amahdeej/sc2-frame-error) by [amahdeej](https://github.com/amahdeej)
- **Alternative host**: [OpenDataLab — Spectrum Challenge 2 Dataset](https://opendatalab.com/OpenDataLab/Spectrum_Challange_2_Dataset)
- **Format**: Pickle file with spectrum sensing data
- **Features**: SNR, MCS, center frequency, bandwidth, PSD (16 bins)
- **Total Features**: 20 dimensions
- **Clients**: 50 (25 in Community A, 25 in Community B)

We sincerely thank the authors of the SC2 data processing project for making the dataset accessible and easy to use.

## 🔧 Algorithm Descriptions

### 1. FedAvg (FL)

Centralized federated learning with weighted average aggregation at a central server.

### 2. Swarm Learning (SL)

Decentralized P2P learning with all-to-all model exchange. No central server required.

### 3. Hierarchical FL (HFL)

Two-level aggregation: edge servers aggregate local models, then global server aggregates edge models.

### 4. ST-SL (Ours)

- **Dynamic Tree**: Adaptive hierarchical structure based on client performance
- **CTME**: Maintains model groups and dynamically selects the most suitable model over long cycles
- **Migration Handling**: Detects and handles client mobility

## 📦 Results Included in this Repository

The `results/` directory is committed to the repository so that the reported figures and tables can be inspected directly. Currently, it contains:

- `section_3_3_1_sc2/` — Cross-region generalization results on the SC2 dataset (Section 3.3.1)
- `ablation_study_sc2/` — Ablation study on the SC2 dataset
- `section_3_3_1/` — Cross-region generalization results on synthetic data

The cross-period experiment (Section 3.3.2) uses a synthetic data distribution constructed by ourselves for the paper under review. Since that data and the associated results are part of the submitted manuscript, they are not included in this public repository yet. The implementation idea remains fully available in the code.

## 📝 Citation

If you use this code in your research, please cite the paper once it is published. The bibtex entry below is a placeholder with the final bibliographic details to be filled in after publication:

```bibtex
@article{stsl2026,
  title={ST-SL: A Spatiotemporal Swarm Learning Architecture for Dynamic Spectrum Access in Edge Computing},
  author={...},        % TODO: fill in author list after publication
  journal={...},       % TODO: fill in venue after publication
  year={2026},         % TODO: confirm year after publication
  note={Placeholder entry — to be updated upon publication}
}
```

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- DARPA for providing the SC2 dataset
- The authors of [sc2-frame-error](https://github.com/amahdeej/sc2-frame-error) for processing and publicly sharing the SC2 Scrimmage 4 data used in this project
- OpenDataLab for hosting the [Spectrum Challenge 2 Dataset](https://opendatalab.com/OpenDataLab/Spectrum_Challange_2_Dataset)
- PyTorch team for the excellent deep learning framework

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact the authors.

---

**Note**: This is a research implementation. For production use, additional optimization and testing may be required.
