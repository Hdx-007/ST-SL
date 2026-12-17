"""
ST-SL消融实验 (Ablation Study)

消融变体:
1. ST-SL (完整版) - 基准
2. ST-SL w/o Dynamic Tree - 移除动态树层次聚合
3. ST-SL w/o CTME - 移除跨时间模型集成
4. ST-SL w/o Both - 同时移除动态树和CTME

实验设置与Section 3.3.1一致:
- 50个客户端
- Community A: 0-24, Community B: 25-49
- 每2轮迁移2个客户端
- 30轮训练
- 时序预测: 60秒窗口预测下一秒
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

from data.synthetic_generator import SyntheticDataGenerator
from data.data_loader import TimeSeriesFederatedDataLoader
from models.cnn2d import CNN2D
from algorithms.stsl.stsl_algorithm import STSLAlgorithm
from algorithms.stsl.stsl_ablation import (
    STSLWithoutDynamicTree,
    STSLWithoutCTME,
    STSLWithoutBoth
)


def run_ablation_experiment(num_rounds=30, device='cuda', seed=42):
    """
    运行ST-SL消融实验
    
    Args:
        num_rounds: 训练轮数
        device: 计算设备
        seed: 随机种子
    """
    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    print("=" * 70)
    print("ST-SL Ablation Study")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Rounds: {num_rounds}")
    print(f"Seed: {seed}")
    print("=" * 70)
    
    # 数据配置
    time_window = 60
    num_clients = 50
    
    # 生成数据
    print("\n[1/5] Generating synthetic data...")
    data_generator = SyntheticDataGenerator(time_window=time_window, freq_bins=10, random_seed=42)
    
    # 使用generate_cross_region_data生成跨区域数据
    train_sequences, test_sequences = data_generator.generate_cross_region_data(
        num_clients=num_clients,
        sequence_length=10000,
        train_ratio=0.8,
        feature_variant=1
    )
    
    data_loader = TimeSeriesFederatedDataLoader(
        train_sequences=train_sequences,
        test_sequences=test_sequences,
        time_window=time_window,
        batch_size=32
    )
    
    # 模型配置
    model_config = {
        'input_channels': 1,
        'num_classes': 2,
        'input_height': time_window,
        'input_width': 10
    }
    
    # 迁移配置
    migration_config = {
        'interval': 2,
        'num_migrations': 1
    }
    
    # 存储结果
    results = {}
    
    # 1. 完整ST-SL
    print("\n[2/5] Running ST-SL (Full)...")
    stsl_full = STSLAlgorithm(
        model_class=CNN2D,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=5,
        num_clients=num_clients,
        branch_factor=3,
        tree_depth=4,
        ctme_interval=5,
        similarity_threshold=0.8,
        fusion_ratio=0.5
    )
    
    history_full = stsl_full.train(
        data_loader=data_loader,
        num_rounds=num_rounds,
        eval_interval=1,
        enable_migration=True,
        migration_config=migration_config
    )
    
    results['ST-SL (Full)'] = {
        'history': history_full,
        'final_acc': history_full['accuracy'][-1],
        'final_f1': history_full['f1'][-1],
        'tree_stats': stsl_full.get_tree_stats(),
        'ctme_stats': stsl_full.get_ctme_stats()
    }
    
    print(f"\nST-SL (Full) - Final Acc: {results['ST-SL (Full)']['final_acc']:.4f}, "
          f"F1: {results['ST-SL (Full)']['final_f1']:.4f}")
    
    # 2. ST-SL w/o Dynamic Tree
    print("\n[3/5] Running ST-SL w/o Dynamic Tree...")
    stsl_no_tree = STSLWithoutDynamicTree(
        model_class=CNN2D,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=5,
        num_clients=num_clients,
        ctme_interval=5,
        similarity_threshold=0.8,
        fusion_ratio=0.5
    )
    
    history_no_tree = stsl_no_tree.train(
        data_loader=data_loader,
        num_rounds=num_rounds,
        eval_interval=1,
        enable_migration=True,
        migration_config=migration_config
    )
    
    results['ST-SL w/o Tree'] = {
        'history': history_no_tree,
        'final_acc': history_no_tree['accuracy'][-1],
        'final_f1': history_no_tree['f1'][-1],
        'ctme_stats': stsl_no_tree.get_ctme_stats()
    }
    
    print(f"\nST-SL w/o Tree - Final Acc: {results['ST-SL w/o Tree']['final_acc']:.4f}, "
          f"F1: {results['ST-SL w/o Tree']['final_f1']:.4f}")
    
    # 3. ST-SL w/o CTME
    print("\n[4/5] Running ST-SL w/o CTME...")
    stsl_no_ctme = STSLWithoutCTME(
        model_class=CNN2D,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=5,
        num_clients=num_clients,
        branch_factor=3,
        tree_depth=4
    )
    
    history_no_ctme = stsl_no_ctme.train(
        data_loader=data_loader,
        num_rounds=num_rounds,
        eval_interval=1,
        enable_migration=True,
        migration_config=migration_config
    )
    
    results['ST-SL w/o CTME'] = {
        'history': history_no_ctme,
        'final_acc': history_no_ctme['accuracy'][-1],
        'final_f1': history_no_ctme['f1'][-1],
        'tree_stats': stsl_no_ctme.get_tree_stats()
    }
    
    print(f"\nST-SL w/o CTME - Final Acc: {results['ST-SL w/o CTME']['final_acc']:.4f}, "
          f"F1: {results['ST-SL w/o CTME']['final_f1']:.4f}")
    
    # 4. ST-SL w/o Both
    print("\n[5/5] Running ST-SL w/o Both...")
    stsl_no_both = STSLWithoutBoth(
        model_class=CNN2D,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=5,
        num_clients=num_clients
    )
    
    history_no_both = stsl_no_both.train(
        data_loader=data_loader,
        num_rounds=num_rounds,
        eval_interval=1,
        enable_migration=True,
        migration_config=migration_config
    )
    
    results['ST-SL w/o Both'] = {
        'history': history_no_both,
        'final_acc': history_no_both['accuracy'][-1],
        'final_f1': history_no_both['f1'][-1]
    }
    
    print(f"\nST-SL w/o Both - Final Acc: {results['ST-SL w/o Both']['final_acc']:.4f}, "
          f"F1: {results['ST-SL w/o Both']['final_f1']:.4f}")
    
    return results


def analyze_ablation_results(results):
    """分析消融实验结果"""
    print("\n" + "=" * 70)
    print("Ablation Study Results Analysis")
    print("=" * 70)
    
    # 基准结果
    baseline_acc = results['ST-SL (Full)']['final_acc']
    baseline_f1 = results['ST-SL (Full)']['final_f1']
    
    print(f"\nBaseline (ST-SL Full): Acc={baseline_acc:.4f}, F1={baseline_f1:.4f}")
    print("-" * 70)
    
    # 各消融变体的影响
    variants = ['ST-SL w/o Tree', 'ST-SL w/o CTME', 'ST-SL w/o Both']
    
    for variant in variants:
        acc = results[variant]['final_acc']
        f1 = results[variant]['final_f1']
        acc_drop = baseline_acc - acc
        f1_drop = baseline_f1 - f1
        
        print(f"\n{variant}:")
        print(f"  Final Acc: {acc:.4f} (Δ = {acc_drop:+.4f})")
        print(f"  Final F1:  {f1:.4f} (Δ = {f1_drop:+.4f})")
    
    # 分析各组件贡献
    print("\n" + "=" * 70)
    print("Component Contribution Analysis")
    print("=" * 70)
    
    # Dynamic Tree的贡献 = (w/o CTME) - (w/o Both)
    # 因为w/o CTME保留了Tree，w/o Both两者都没有
    tree_contribution_acc = results['ST-SL w/o CTME']['final_acc'] - results['ST-SL w/o Both']['final_acc']
    tree_contribution_f1 = results['ST-SL w/o CTME']['final_f1'] - results['ST-SL w/o Both']['final_f1']
    
    # CTME的贡献 = (w/o Tree) - (w/o Both)
    ctme_contribution_acc = results['ST-SL w/o Tree']['final_acc'] - results['ST-SL w/o Both']['final_acc']
    ctme_contribution_f1 = results['ST-SL w/o Tree']['final_f1'] - results['ST-SL w/o Both']['final_f1']
    
    # 协同效应 = Full - (w/o Both) - Tree贡献 - CTME贡献
    synergy_acc = baseline_acc - results['ST-SL w/o Both']['final_acc'] - tree_contribution_acc - ctme_contribution_acc
    synergy_f1 = baseline_f1 - results['ST-SL w/o Both']['final_f1'] - tree_contribution_f1 - ctme_contribution_f1
    
    print(f"\nDynamic Tree Contribution:")
    print(f"  Accuracy: {tree_contribution_acc:+.4f}")
    print(f"  F1 Score: {tree_contribution_f1:+.4f}")
    
    print(f"\nCTME Contribution:")
    print(f"  Accuracy: {ctme_contribution_acc:+.4f}")
    print(f"  F1 Score: {ctme_contribution_f1:+.4f}")
    
    print(f"\nSynergy Effect (Tree + CTME):")
    print(f"  Accuracy: {synergy_acc:+.4f}")
    print(f"  F1 Score: {synergy_f1:+.4f}")
    
    return {
        'tree_contribution': {'acc': tree_contribution_acc, 'f1': tree_contribution_f1},
        'ctme_contribution': {'acc': ctme_contribution_acc, 'f1': ctme_contribution_f1},
        'synergy': {'acc': synergy_acc, 'f1': synergy_f1}
    }


def save_ablation_results(results, output_dir='results/ablation_study'):
    """保存消融实验结果"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/tables", exist_ok=True)
    os.makedirs(f"{output_dir}/figures", exist_ok=True)
    
    # 保存对比表格
    table_data = []
    for name, data in results.items():
        table_data.append({
            'Algorithm': name,
            'Final Accuracy': f"{data['final_acc']:.4f}",
            'Final F1': f"{data['final_f1']:.4f}"
        })
    
    df = pd.DataFrame(table_data)
    df.to_csv(f"{output_dir}/tables/ablation_comparison.csv", index=False)
    print(f"\nSaved comparison table to {output_dir}/tables/ablation_comparison.csv")
    
    # 绘制对比图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy曲线
    for name, data in results.items():
        axes[0].plot(data['history']['rounds'], data['history']['accuracy'], 
                    marker='o', label=name, linewidth=2)
    axes[0].set_xlabel('Round')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Ablation Study: Accuracy Comparison')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # F1曲线
    for name, data in results.items():
        axes[1].plot(data['history']['rounds'], data['history']['f1'], 
                    marker='s', label=name, linewidth=2)
    axes[1].set_xlabel('Round')
    axes[1].set_ylabel('F1 Score')
    axes[1].set_title('Ablation Study: F1 Score Comparison')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/figures/ablation_curves.png", dpi=300, bbox_inches='tight')
    print(f"Saved curves to {output_dir}/figures/ablation_curves.png")
    
    # 绘制柱状图对比
    fig, ax = plt.subplots(figsize=(10, 6))
    
    algorithms = list(results.keys())
    accuracies = [results[name]['final_acc'] for name in algorithms]
    f1_scores = [results[name]['final_f1'] for name in algorithms]
    
    x = np.arange(len(algorithms))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
    bars2 = ax.bar(x + width/2, f1_scores, width, label='F1 Score', alpha=0.8)
    
    ax.set_xlabel('Algorithm Variant')
    ax.set_ylabel('Score')
    ax.set_title('ST-SL Ablation Study: Final Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, rotation=15, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/figures/ablation_bar_chart.png", dpi=300, bbox_inches='tight')
    print(f"Saved bar chart to {output_dir}/figures/ablation_bar_chart.png")
    
    plt.close('all')


def main():
    """主函数"""
    # 检查CUDA可用性
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 运行消融实验
    results = run_ablation_experiment(num_rounds=30, device=device, seed=42)
    
    # 分析结果
    contribution_analysis = analyze_ablation_results(results)
    
    # 保存结果
    save_ablation_results(results)
    
    print("\n" + "=" * 70)
    print("Ablation Study Completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
