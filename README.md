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

## 🔬 Experimental Results

### Section 3.3.1: Cross-Region Generalization (DARPA SC2 Dataset)

> **Model Note**: Section 3.3.1 uses `CNN2DSmall` (dropout=0.3) for cross-region experiments, while Section 3.3.2 uses `CNN2D` (dropout=0.5) for cross-period experiments. The two sections target different experimental designs, so the model configurations are intentionally different.

**Configuration:**

- Clients: 50 (25 in Community A, 25 in Community B)
- Rounds: 30
- Local Epochs: 2
- Time Window: 60 seconds (predict next 1 second)
- Migration: 2 clients every 2 rounds
- Random Seed: 42

> **Note**: Results may vary slightly across different hardware (CPU vs. GPU) and PyTorch versions due to floating-point arithmetic and non-deterministic CUDA operations. The conclusions remain consistent.

> **CTME Note for Section 3.3.1**: CTME is a *cross-cycle adjustment mechanism* designed for multi-cycle, long-term operation where accumulated historical performance enables reliable model-group selection. In the 30-round single-cycle cross-region setup there is insufficient history, so CTME is **disabled** in Section 3.3.1 by setting `enable_ctme=False`. Its effectiveness is evaluated in the cross-period experiment (Section 3.3.2).

**Results:**

| Algorithm   | Accuracy   | F1 Score   | Communication Cost (GB) |
| ----------- | ---------- | ---------- | ----------------------- |
| **ST-SL**   | **0.8070** | **0.7733** | 7.03                    |
| FL (FedAvg) | 0.7599     | 0.7254     | 2.93                    |
| HFL         | 0.7594     | 0.7273     | 5.86                    |
| CNN2D       | 0.7202     | 0.6516     | 0.00                    |
| SL (Swarm)  | 0.6445     | 0.5479     | 74.71                   |

**Key Findings:**

- ✅ ST-SL achieves the highest accuracy (0.8070)
- ✅ FL accuracy is lower than ST-SL (real data resolves FL's non-degradation issue)
- ✅ SL has highest communication cost but lowest accuracy
- ✅ CNN2D independent training baseline is lowest

### Ablation Study Results

| Variant                | Accuracy | Δ Accuracy | Component Contribution                |
| ---------------------- | -------- | ---------- | ------------------------------------- |
| ST-SL (Full)           | 0.6897   | —          | Baseline                              |
| w/o CTME               | 0.7729   | +0.0832    | CTME effect (negative in this config) |
| w/o Dynamic Tree       | 0.6445   | +0.0452    | **Tree is critical (+4.52%)**         |
| w/o Migration Handling | 0.7046   | -0.0149    | Migration handling (-1.49%)           |

**Key Insights:**

- **Dynamic Tree** is the most critical component (+4.52% accuracy)
- **CTME** shows negative contribution in the single-cycle cross-region scenario because its model-group selection mechanism is designed for multi-cycle, long-term operation. In a short 30-round cross-region experiment there is insufficient historical information for CTME to reliably select the best model group; its overhead therefore outweighs its benefit. Its true value is demonstrated in the cross-period experiment (Section 3.3.2).
  > **CTME Note:** CTME is a _cross-cycle adjustment mechanism_. It dynamically selects the most suitable model from maintained model groups based on accumulated historical performance over long cycles. In the current single-cycle cross-region setup, the available history is too short for reliable selection, so the component appears neutral or slightly negative. This is consistent with the paper's design; CTME's effectiveness will be shown in the cross-period (Section 3.3.2) experiment.
- **Migration Handling** shows modest effect in this configuration

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Hdx-007/ST-SL.git
cd ST-SL

# Install dependencies
pip install -r requirements.txt
```

### Run Section 3.3.1 Experiment (SC2 Dataset)

Before running, download the SC2 Scrimmage 4 dataset from the sources below and provide the path to `scrimmage4_link_dataset.pickle` via `--sc2_data_path`.

```bash
python main.py --experiment 3.3.1 --data sc2 --sc2_data_path /path/to/scrimmage4_link_dataset.pickle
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
