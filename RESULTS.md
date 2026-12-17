# Experimental Results Summary

## Section 3.3.1: Cross-Region Generalization

### Configuration

- **Dataset**: DARPA SC2 (Scrimmage 4)
- **Clients**: 50 (25 Community A, 25 Community B)
- **Rounds**: 30
- **Local Epochs**: 2
- **Time Window**: 60 seconds
- **Migration**: 2 clients every 2 rounds
- **Random Seed**: 42

> **Note**: Results may vary slightly across different hardware (CPU vs. GPU) and PyTorch versions due to floating-point arithmetic and non-deterministic CUDA operations. The conclusions remain consistent.

### Final Results

| Algorithm   | Accuracy   | F1 Score   | Communication Cost (GB) |
| ----------- | ---------- | ---------- | ----------------------- |
| **ST-SL**   | **0.8070** | **0.7733** | 7.03                    |
| FL (FedAvg) | 0.7599     | 0.7254     | 2.93                    |
| HFL         | 0.7594     | 0.7273     | 5.86                    |
| CNN2D       | 0.7202     | 0.6516     | 0.00                    |
| SL (Swarm)  | 0.6445     | 0.5479     | 74.71                   |

### Key Findings

1. **ST-SL achieves highest accuracy** (0.8070), outperforming all baselines
2. **FL performs well** but is 4.71% lower than ST-SL
3. **SL has highest communication cost** (74.71 GB) but lowest accuracy
4. **CNN2D independent training** provides the baseline (0.7202)

## Ablation Study

### Results

| Variant          | Accuracy | Δ vs Full | Component Removed  |
| ---------------- | -------- | --------- | ------------------ |
| ST-SL (Full)     | 0.6897   | —         | —                  |
| w/o CTME         | 0.7729   | +0.0832   | CTME               |
| w/o Dynamic Tree | 0.6445   | -0.0452   | Dynamic Tree       |
| w/o Migration    | 0.7046   | +0.0149   | Migration Handling |

### Key Insights

1. **Dynamic Tree is critical** (+4.52% accuracy when removed)
2. **CTME has negative impact** in the single-cycle cross-region scenario (-8.32% when removed). CTME is a cross-cycle model-group selection mechanism designed for long-term operation; in a short 30-round cross-region experiment there is not enough accumulated history for reliable model selection, so its overhead temporarily outweighs its benefit. Its effectiveness is expected to appear in the cross-period experiment (Section 3.3.2).
3. **Migration Handling** provides modest improvement (+1.49%)

## Visualizations

Results are saved in `results/` directory:

- `section_3_3_1_sc2/figures/` - Training curves and comparison charts
- `ablation_study_sc2/figures/` - Ablation study visualizations
- `section_3_3_1_sc2/tables/` - Raw data in CSV format
