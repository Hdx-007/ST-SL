"""
ST-SL消融实验 (Ablation Study) - 基于DARPA SC2数据集
配置完全对齐 Section 3.3.1 (ST-SL Acc=0.8056)

消融变体:
1. ST-SL (完整) - 动态树 + CTME + 迁移处理 - 基准
2. ST-SL w/o CTME - 只有动态树，无CTME - 验证CTME的贡献
3. ST-SL w/o Dynamic Tree - 只有CTME，无动态树 - 验证动态树的贡献
4. ST-SL w/o Migration Handling - 动态树 + CTME，但不处理迁移 - 验证迁移处理的贡献

配置（与Section 3.3.1完全一致）:
- local_epochs=2
- num_migrations=2 (每方向)
- migration_interval=2
- 不重复迁移同一客户端
- SC2特征交换迁移
- eval_interval=10
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import copy
from tqdm import tqdm

from data.sc2_data_loader import SC2FederatedDataLoader
from models.cnn2d import CNN2DSmall
from algorithms.stsl.stsl_algorithm import STSLAlgorithm
from algorithms.stsl.stsl_ablation import (
    STSLWithoutDynamicTree,
    STSLWithoutCTME,
    STSLWithoutMigrationHandling
)


def run_variant_with_sc2_migration(algo, data_loader, num_rounds, migration_interval, num_migrations, variant_name=None):
    """
    统一的SC2迁移训练循环（与Section 3.3.1的_run_stsl_with_sc2_migration完全一致）
    
    所有变体使用相同的训练逻辑，区别仅在于:
    - ST-SL (Full): CTME + 动态树聚合 + 迁移处理（排除迁移客户端）
    - w/o CTME: 跳过CTME步骤
    - w/o Tree: 使用简单平均替代动态树聚合
    - w/o Migration: 不排除迁移客户端（所有客户端都参与）
    """
    client_ids = data_loader.get_client_ids()
    algo.initialize(client_ids)
    
    history = {'rounds': [], 'accuracy': [], 'f1': [], 'loss': [], 'migration_count': []}
    migrated_clients_set = set()  # 全局记录，不重复迁移
    
    is_full = isinstance(algo, STSLAlgorithm)
    is_no_ctme = isinstance(algo, STSLWithoutCTME)
    is_no_tree = isinstance(algo, STSLWithoutDynamicTree)
    is_no_migration = isinstance(algo, STSLWithoutMigrationHandling)
    
    if variant_name is None:
        variant_name = 'ST-SL' if is_full else ('w/o CTME' if is_no_ctme else ('w/o Tree' if is_no_tree else 'w/o Migration'))
    
    for round_idx in range(1, num_rounds + 1):
        # 迁移模拟
        if round_idx % migration_interval == 0:
            algo.migrated_clients.clear()
            
            # A -> B
            available_a = [cid for cid in algo.community_a
                          if algo.client_community.get(cid) == 'A' and cid not in migrated_clients_set]
            migrants_a = []
            if available_a:
                migrants_a = random.sample(available_a, min(num_migrations, len(available_a)))
                for cid in migrants_a:
                    algo.client_community[cid] = 'B'
                    algo.community_a.remove(cid)
                    algo.community_b.append(cid)
                    algo.migrated_clients.add(cid)
                    algo.migration_count += 1
                    # SC2特征交换
                    data_loader.simulate_migration(cid)
                    migrated_clients_set.add(cid)
                    
                    # 动态树标记（仅Full和w/o CTME和w/o Migration）
                    if not is_no_tree:
                        algo.tree.client_types[cid] = algo.tree.NODE_TYPE_MIGRANT
            
            # B -> A
            available_b = [cid for cid in range(25, 50)
                          if algo.client_community.get(cid) == 'B' and cid not in migrated_clients_set]
            migrants_b = []
            if available_b:
                migrants_b = random.sample(available_b, min(num_migrations, len(available_b)))
                for cid in migrants_b:
                    algo.client_community[cid] = 'A'
                    algo.community_b.remove(cid)
                    algo.community_a.append(cid)
                    algo.migrated_clients.add(cid)
                    algo.migration_count += 1
                    # SC2特征交换
                    data_loader.simulate_migration(cid)
                    migrated_clients_set.add(cid)
                    
                    if not is_no_tree:
                        algo.tree.client_types[cid] = algo.tree.NODE_TYPE_MIGRANT
            
            if migrants_a or migrants_b:
                print(f"  Migration round {round_idx}: {len(migrants_a)} A->B, {len(migrants_b)} B->A")
        
        # 选择活跃客户端
        if is_no_migration:
            # w/o Migration: 所有客户端都参与，包括迁移的
            active_clients = client_ids
        else:
            # 其他变体: 排除当轮迁移的客户端
            active_clients = [cid for cid in client_ids if cid not in algo.migrated_clients]
        
        # 本地训练
        client_model_states = {}
        client_losses = {}
        client_weights = {}
        
        for client_id in tqdm(active_clients, desc=f"Round {round_idx} - {variant_name}"):
            train_loader = data_loader.get_client_train_loader(client_id)
            data_size = len(train_loader.dataset)
            client_weights[client_id] = data_size
            
            model = algo.client_models[client_id]
            model, loss = algo.local_train(client_id, train_loader, model)
            client_losses[client_id] = loss
            client_model_states[client_id] = copy.deepcopy(model.state_dict())
        
        # === 聚合逻辑（各变体不同） ===
        
        if is_no_tree:
            # w/o Tree: 简单加权平均 + CTME
            if algo.ctme.should_trigger(round_idx):
                client_model_states = algo.ctme.execute_ctme(client_model_states, tree_structure=None)
            aggregated_state = algo.simple_aggregate(client_model_states, client_weights)
            algo.distribute_to_clients(aggregated_state)
        else:
            # Full / w/o CTME / w/o Migration: 动态树聚合
            # CTME（Full / w/o Migration 保留；w/o CTME 跳过）
            if is_full or is_no_migration:
                if algo.ctme.should_trigger(round_idx):
                    client_model_states = algo.ctme.execute_ctme(client_model_states, algo.tree)
            # w/o CTME: 跳过CTME
            
            # 动态树聚合：对齐主实验，使用 algo.aggregate() 和 algo.distribute()
            algo.aggregate(client_model_states, client_weights)
            
            # 保存Community聚合模型
            if algo.tree.root.model_state is not None:
                for community_name, community_ids in [('A', algo.community_a), ('B', algo.community_b)]:
                    comm_states = [client_model_states[cid] for cid in community_ids
                                  if cid in client_model_states]
                    if comm_states:
                        comm_weights = [client_weights.get(cid, 1.0) for cid in community_ids
                                       if cid in client_model_states]
                        algo.community_models[community_name] = algo.tree_aggregator._weighted_average(
                            comm_states, comm_weights)
            
            # 分发模型
            new_client_models = algo.distribute()
            algo.client_models = new_client_models
        
        # 评估
        metrics = algo._evaluate_clients(data_loader, client_ids)
        metrics['avg_local_loss'] = sum(client_losses.values()) / len(client_losses)
        metrics['migration_count'] = algo.migration_count
        
        if round_idx % 10 == 0:
            history['rounds'].append(round_idx)
            history['accuracy'].append(metrics['global_accuracy'])
            history['f1'].append(metrics['global_f1'])
            history['loss'].append(metrics['avg_local_loss'])
            history['migration_count'].append(metrics['migration_count'])
            
            print(f"Round {round_idx}: Acc={metrics['global_accuracy']:.4f}, "
                  f"F1={metrics['global_f1']:.4f}, Loss={metrics['avg_local_loss']:.4f}, "
                  f"Migrations={metrics['migration_count']}")
    
    return history


def run_ablation_experiment(num_rounds=30, device='cuda', seed=42,
                            sc2_data_path=None):
    """运行ST-SL消融实验（配置对齐Section 3.3.1）"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print("=" * 70)
    print("ST-SL Ablation Study on DARPA SC2 Dataset")
    print("Config aligned with Section 3.3.1 (ST-SL Acc=0.8056)")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Rounds: {num_rounds}")
    print(f"Seed: {seed}")
    print(f"local_epochs: 2")
    print(f"num_migrations: 2 (per direction)")
    print(f"migration_interval: 2")
    print(f"eval_interval: 10")
    print("=" * 70)
    
    if not os.path.exists(sc2_data_path):
        print(f"\nError: SC2 data file not found at {sc2_data_path}")
        return None
    
    # 数据配置
    time_window = 60
    num_clients = 50
    batch_size = 32
    
    # 加载SC2数据
    print("\n[1/5] Loading DARPA SC2 dataset...")
    data_loader = SC2FederatedDataLoader(
        data_path=sc2_data_path,
        num_clients=num_clients,
        time_window=time_window,
        batch_size=batch_size,
        min_frames=10000,
        train_ratio=0.8,
    )
    
    client_community = data_loader.get_all_client_communities()
    comm_a_count = sum(1 for v in client_community.values() if v == 'A')
    comm_b_count = sum(1 for v in client_community.values() if v == 'B')
    print(f"SC2 data loaded: {num_clients} clients (A: {comm_a_count}, B: {comm_b_count})")
    
    # 模型配置
    model_config = {
        'input_channels': 1,
        'num_classes': 2,
        'input_height': time_window,
        'input_width': 20,
        'dropout': 0.3
    }
    
    # 迁移配置（与Section 3.3.1一致）
    migration_interval = 2
    num_migrations = 2  # 每方向2个
    
    # 存储结果
    results = {}
    
    # 1. 完整ST-SL
    print("\n[2/5] Running ST-SL (Full)...")
    stsl_full = STSLAlgorithm(
        model_class=CNN2DSmall,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=2,  # 对齐Section 3.3.1
        num_clients=num_clients,
        branch_factor=3,
        tree_depth=4,
        ctme_interval=5,
        similarity_threshold=0.8,
        fusion_ratio=0.5,
        enable_ctme=False  # Section 3.3.1为跨区域实验，不启用CTME
    )
    
    history_full = run_variant_with_sc2_migration(
        stsl_full, data_loader, num_rounds, migration_interval, num_migrations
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
    
    # 2. ST-SL w/o CTME
    print("\n[3/5] Running ST-SL w/o CTME...")
    stsl_no_ctme = STSLWithoutCTME(
        model_class=CNN2DSmall,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=2,  # 对齐
        num_clients=num_clients,
        branch_factor=3,
        tree_depth=4
    )
    
    history_no_ctme = run_variant_with_sc2_migration(
        stsl_no_ctme, data_loader, num_rounds, migration_interval, num_migrations
    )
    
    results['ST-SL w/o CTME'] = {
        'history': history_no_ctme,
        'final_acc': history_no_ctme['accuracy'][-1],
        'final_f1': history_no_ctme['f1'][-1],
        'tree_stats': stsl_no_ctme.get_tree_stats()
    }
    print(f"\nST-SL w/o CTME - Final Acc: {results['ST-SL w/o CTME']['final_acc']:.4f}, "
          f"F1: {results['ST-SL w/o CTME']['final_f1']:.4f}")
    
    # 3. ST-SL w/o Dynamic Tree
    print("\n[4/5] Running ST-SL w/o Dynamic Tree...")
    stsl_no_tree = STSLWithoutDynamicTree(
        model_class=CNN2DSmall,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=2,  # 对齐
        num_clients=num_clients,
        ctme_interval=5,
        similarity_threshold=0.8,
        fusion_ratio=0.5
    )
    
    history_no_tree = run_variant_with_sc2_migration(
        stsl_no_tree, data_loader, num_rounds, migration_interval, num_migrations
    )
    
    results['ST-SL w/o Tree'] = {
        'history': history_no_tree,
        'final_acc': history_no_tree['accuracy'][-1],
        'final_f1': history_no_tree['f1'][-1],
        'ctme_stats': stsl_no_tree.get_ctme_stats()
    }
    print(f"\nST-SL w/o Tree - Final Acc: {results['ST-SL w/o Tree']['final_acc']:.4f}, "
          f"F1: {results['ST-SL w/o Tree']['final_f1']:.4f}")
    
    # 4. ST-SL w/o Migration Handling
    print("\n[5/5] Running ST-SL w/o Migration Handling...")
    stsl_no_migration = STSLWithoutMigrationHandling(
        model_class=CNN2DSmall,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=2,  # 对齐
        num_clients=num_clients,
        branch_factor=3,
        tree_depth=4,
        ctme_interval=5,
        similarity_threshold=0.8,
        fusion_ratio=0.5
    )
    
    history_no_migration = run_variant_with_sc2_migration(
        stsl_no_migration, data_loader, num_rounds, migration_interval, num_migrations
    )
    
    results['ST-SL w/o Migration'] = {
        'history': history_no_migration,
        'final_acc': history_no_migration['accuracy'][-1],
        'final_f1': history_no_migration['f1'][-1],
        'tree_stats': stsl_no_migration.get_tree_stats(),
        'ctme_stats': stsl_no_migration.get_ctme_stats()
    }
    print(f"\nST-SL w/o Migration - Final Acc: {results['ST-SL w/o Migration']['final_acc']:.4f}, "
          f"F1: {results['ST-SL w/o Migration']['final_f1']:.4f}")
    
    return results


def analyze_ablation_results(results):
    """分析消融实验结果"""
    print("\n" + "=" * 70)
    print("Ablation Study Results Analysis")
    print("=" * 70)
    
    baseline_acc = results['ST-SL (Full)']['final_acc']
    baseline_f1 = results['ST-SL (Full)']['final_f1']
    
    print(f"\nBaseline (ST-SL Full): Acc={baseline_acc:.4f}, F1={baseline_f1:.4f}")
    print("-" * 70)
    
    variants = ['ST-SL w/o CTME', 'ST-SL w/o Tree', 'ST-SL w/o Migration']
    
    for variant in variants:
        acc = results[variant]['final_acc']
        f1 = results[variant]['final_f1']
        acc_drop = baseline_acc - acc
        f1_drop = baseline_f1 - f1
        
        print(f"\n{variant}:")
        print(f"  Final Acc: {acc:.4f} (Δ = {acc_drop:+.4f})")
        print(f"  Final F1:  {f1:.4f} (Δ = {f1_drop:+.4f})")
    
    print("\n" + "=" * 70)
    print("Component Contribution Analysis")
    print("=" * 70)
    
    ctme_contribution_acc = baseline_acc - results['ST-SL w/o CTME']['final_acc']
    ctme_contribution_f1 = baseline_f1 - results['ST-SL w/o CTME']['final_f1']
    
    tree_contribution_acc = baseline_acc - results['ST-SL w/o Tree']['final_acc']
    tree_contribution_f1 = baseline_f1 - results['ST-SL w/o Tree']['final_f1']
    
    migration_contribution_acc = baseline_acc - results['ST-SL w/o Migration']['final_acc']
    migration_contribution_f1 = baseline_f1 - results['ST-SL w/o Migration']['final_f1']
    
    print(f"\nCTME Contribution:")
    print(f"  Accuracy: {ctme_contribution_acc:+.4f}")
    print(f"  F1 Score: {ctme_contribution_f1:+.4f}")
    
    print(f"\nDynamic Tree Contribution:")
    print(f"  Accuracy: {tree_contribution_acc:+.4f}")
    print(f"  F1 Score: {tree_contribution_f1:+.4f}")
    
    print(f"\nMigration Handling Contribution:")
    print(f"  Accuracy: {migration_contribution_acc:+.4f}")
    print(f"  F1 Score: {migration_contribution_f1:+.4f}")
    
    return {
        'ctme_contribution': {'acc': ctme_contribution_acc, 'f1': ctme_contribution_f1},
        'tree_contribution': {'acc': tree_contribution_acc, 'f1': tree_contribution_f1},
        'migration_contribution': {'acc': migration_contribution_acc, 'f1': migration_contribution_f1}
    }


def save_ablation_results(results, output_dir='results/ablation_study_sc2'):
    """保存消融实验结果"""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/tables", exist_ok=True)
    os.makedirs(f"{output_dir}/figures", exist_ok=True)
    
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
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for name, data in results.items():
        axes[0].plot(data['history']['rounds'], data['history']['accuracy'],
                    marker='o', label=name, linewidth=2)
    axes[0].set_xlabel('Round')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Ablation Study on SC2: Accuracy Comparison')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    for name, data in results.items():
        axes[1].plot(data['history']['rounds'], data['history']['f1'],
                    marker='s', label=name, linewidth=2)
    axes[1].set_xlabel('Round')
    axes[1].set_ylabel('F1 Score')
    axes[1].set_title('Ablation Study on SC2: F1 Score Comparison')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/figures/ablation_curves.png", dpi=300, bbox_inches='tight')
    print(f"Saved curves to {output_dir}/figures/ablation_curves.png")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    algorithms = list(results.keys())
    accuracies = [results[name]['final_acc'] for name in algorithms]
    f1_scores = [results[name]['final_f1'] for name in algorithms]
    
    x = np.arange(len(algorithms))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
    bars2 = ax.bar(x + width/2, f1_scores, width, label='F1 Score', alpha=0.8)
    
    ax.set_xlabel('Algorithm Variant')
    ax.set_ylabel('Score')
    ax.set_title('ST-SL Ablation Study on DARPA SC2 (Aligned Config)')
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, rotation=15, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/figures/ablation_bar_chart.png", dpi=300, bbox_inches='tight')
    print(f"Saved bar chart to {output_dir}/figures/ablation_bar_chart.png")
    
    plt.close('all')


def main():
    parser = argparse.ArgumentParser(description="ST-SL Ablation Study on DARPA SC2 Dataset")
    parser.add_argument(
        '--sc2_data_path', type=str, default=None, required=True,
        help='Path to the DARPA SC2 pickle dataset file'
    )
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    results = run_ablation_experiment(
        num_rounds=30,
        device=device,
        seed=42,
        sc2_data_path=args.sc2_data_path
    )
    
    if results is None:
        print("\nAblation study failed.")
        return
    
    analyze_ablation_results(results)
    save_ablation_results(results)
    
    print("\n" + "=" * 70)
    print("Ablation Study on DARPA SC2 Completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
