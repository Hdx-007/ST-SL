"""
Section 3.3.1 消融实验（DARPA SC2）

团队定稿口径：
- 每个 client 训练集按时间切最后 20% 作 validation；test 只在最终评估一次
- 每两轮、每方向 1 个 client 迁移
- F1>=0.5 连续 5 轮且方差<0.01 则提前停止，最多 30 轮
- 每个变体使用独立数据快照（--legacy_behavior 可恢复旧的共享 loader 行为）
"""
import os
import copy
import random
import argparse

import numpy as np
import torch
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt

from data.sc2_data_loader import SC2FederatedDataLoader
from algorithms.stsl.stsl_algorithm import STSLAlgorithm
from algorithms.stsl.stsl_ablation import (
    STSLWithoutCTME,
    STSLWithoutDynamicTree,
    STSLWithoutMigrationHandling,
)
from models.cnn2d import CNN2D, CNN2DSmall

VARIANT_NAMES = [
    'ST-SL (Full)',
    'ST-SL w/o CTME',
    'ST-SL w/o Tree',
    'ST-SL w/o Migration Handling',
]


def run_variant_with_sc2_migration(algo, data_loader, num_rounds, migration_interval,
                                   num_migrations, variant_name=None, eval_interval=1):
    """统一的 SC2 训练循环；所有变体只通过组件开关区分。"""
    client_ids = data_loader.get_client_ids()
    algo.initialize(client_ids)

    history = {'rounds': [], 'accuracy': [], 'f1': [], 'loss': [], 'migration_count': []}
    migrated_clients_set = set()

    is_no_tree = isinstance(algo, STSLWithoutDynamicTree)
    is_no_migration = isinstance(algo, STSLWithoutMigrationHandling)

    if variant_name is None:
        variant_name = type(algo).__name__

    ctme_enabled = bool(getattr(algo, 'enable_ctme', False))
    ctme_interval = getattr(getattr(algo, 'ctme', None), 'interval', None)
    print(f"[{variant_name}] CTME enabled={ctme_enabled}, interval={ctme_interval}, "
          f"migration={'off' if is_no_migration else 'handled'}")

    val_view = data_loader.validation_view()

    for round_idx in range(1, num_rounds + 1):
        algo.round += 1

        # 迁移：每两轮、每方向 1 个 client
        if round_idx % migration_interval == 0:
            algo.migrated_clients.clear()
            migrants_a = []
            migrants_b = []

            available_a = [cid for cid in algo.community_a
                           if algo.client_community.get(cid) == 'A'
                           and cid not in migrated_clients_set]
            if available_a:
                migrants_a = random.sample(available_a, min(num_migrations, len(available_a)))
                for cid in migrants_a:
                    algo.client_community[cid] = 'B'
                    algo.community_a.remove(cid)
                    algo.community_b.append(cid)
                    algo.migrated_clients.add(cid)
                    algo.migration_count += 1
                    data_loader.simulate_migration(cid)
                    migrated_clients_set.add(cid)
                    if not is_no_tree:
                        algo.tree.remount_client(cid, 'B')

            available_b = [cid for cid in range(25, 50)
                           if algo.client_community.get(cid) == 'B'
                           and cid not in migrated_clients_set]
            if available_b:
                migrants_b = random.sample(available_b, min(num_migrations, len(available_b)))
                for cid in migrants_b:
                    algo.client_community[cid] = 'A'
                    algo.community_b.remove(cid)
                    algo.community_a.append(cid)
                    algo.migrated_clients.add(cid)
                    algo.migration_count += 1
                    data_loader.simulate_migration(cid)
                    migrated_clients_set.add(cid)
                    if not is_no_tree:
                        algo.tree.remount_client(cid, 'A')

            if migrants_a or migrants_b:
                print(f"  Migration round {round_idx}: "
                      f"{len(migrants_a)} A->B, {len(migrants_b)} B->A")

        # 迁移处理开关：w/o Migration Handling 时迁移事件照常发生，但不排除迁移 client
        if is_no_migration:
            active_clients = client_ids
        else:
            active_clients = [cid for cid in client_ids if cid not in algo.migrated_clients]

        # 本地训练
        client_model_states = {}
        client_losses = {}
        client_weights = {}

        for client_id in tqdm(active_clients, desc=f"Round {round_idx} - {variant_name}"):
            train_loader = data_loader.get_client_train_loader(client_id)
            client_weights[client_id] = len(train_loader.dataset)
            model = algo.client_models[client_id]
            model, loss = algo.local_train(client_id, train_loader, model)
            client_losses[client_id] = loss
            client_model_states[client_id] = copy.deepcopy(model.state_dict())

        # CTME：统一按开关执行
        if ctme_enabled and algo.ctme.should_trigger(algo.round):
            tree_arg = None if is_no_tree else algo.tree
            client_model_states = algo.ctme.execute_ctme(client_model_states, tree_arg)

        # 聚合
        if is_no_tree:
            aggregated_state = algo.simple_aggregate(client_model_states, client_weights)
            algo.distribute_to_clients(aggregated_state)
        else:
            algo.aggregate(client_model_states, client_weights)

            # 保存 Community 聚合模型（迁移重建用）
            if algo.tree.root.model_state is not None:
                for community_name, community_ids in [('A', algo.community_a), ('B', algo.community_b)]:
                    comm_states = [client_model_states[cid] for cid in community_ids
                                   if cid in client_model_states]
                    if comm_states:
                        comm_weights = [client_weights.get(cid, 1.0) for cid in community_ids
                                        if cid in client_model_states]
                        algo.community_models[community_name] = (
                            algo.tree_aggregator._weighted_average(comm_states, comm_weights)
                        )

            algo.client_models = algo.distribute()

        # 训练期评估：validation
        metrics = algo._evaluate_clients(val_view, client_ids)
        metrics['avg_local_loss'] = sum(client_losses.values()) / max(len(client_losses), 1)
        metrics['migration_count'] = algo.migration_count

        if round_idx % eval_interval == 0 or round_idx == num_rounds:
            history['rounds'].append(round_idx)
            history['accuracy'].append(metrics['global_accuracy'])
            history['f1'].append(metrics['global_f1'])
            history['loss'].append(metrics['avg_local_loss'])
            history['migration_count'].append(metrics['migration_count'])

            print(f"Round {round_idx}: Val Acc={metrics['global_accuracy']:.4f}, "
                  f"F1={metrics['global_f1']:.4f}, Loss={metrics['avg_local_loss']:.4f}, "
                  f"Migrations={metrics['migration_count']}")

        if algo.check_convergence(metrics['global_f1'], round_idx):
            print(f"[{variant_name}] Converged at round {round_idx} "
                  f"(F1={metrics['global_f1']:.4f})")
            break

    # test 只在训练结束后评估一次
    test_metrics = algo.evaluate_final(data_loader)

    summary = {
        'final_acc': test_metrics['global_accuracy'],
        'final_f1': test_metrics['global_f1'],
        'best_val_acc': max(history['accuracy']) if history['accuracy'] else 0.0,
        'best_val_f1': max(history['f1']) if history['f1'] else 0.0,
        'final_val_acc': history['accuracy'][-1] if history['accuracy'] else 0.0,
        'convergence_round': algo.convergence_round,
        'rounds_run': history['rounds'][-1] if history['rounds'] else 0,
        'migration_count': algo.migration_count,
    }
    if hasattr(algo, 'ctme'):
        stats = algo.ctme.get_stats()
        summary['ctme_stats'] = stats
        print(f"[{variant_name}] CTME triggers={stats['trigger_count']}, "
              f"fusions={stats['fusion_count']}, "
              f"avg_fusions_per_trigger={stats['avg_fusions_per_trigger']:.2f}")
    if hasattr(algo, 'get_tree_stats'):
        summary['tree_stats'] = algo.get_tree_stats()

    print(f"[{variant_name}] Test Acc={summary['final_acc']:.4f}, "
          f"F1={summary['final_f1']:.4f}, "
          f"Best Val Acc={summary['best_val_acc']:.4f}, "
          f"Converged={summary['convergence_round']}")
    return history, summary


def run_ablation_experiment(num_rounds=30, device='cuda', seed=42,
                            sc2_data_path=None, legacy_behavior=False,
                            max_batches=None, eval_interval=1,
                            val_ratio=0.2, model_name='CNN2DSmall'):
    """运行 ST-SL 消融实验（配置对齐 Section 3.3.1）。"""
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
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Rounds: {num_rounds}")
    print(f"Seed: {seed}")
    print(f"local_epochs: 2")
    print(f"num_migrations: 1 (per direction, every 2 rounds)")
    print(f"migration_interval: 2")
    print(f"eval_interval: {eval_interval}")
    print(f"val_ratio: {val_ratio}")
    print(f"model: {model_name}")
    print(f"max_batches_per_client: {max_batches}")
    print(f"legacy_behavior: {legacy_behavior}")
    print("=" * 70)

    if not sc2_data_path or not os.path.exists(sc2_data_path):
        print(f"\nError: SC2 data file not found at {sc2_data_path}")
        return None

    time_window = 60
    num_clients = 50
    batch_size = 32

    print("\n[1/5] Loading DARPA SC2 dataset...")
    data_loader = SC2FederatedDataLoader(
        data_path=sc2_data_path,
        num_clients=num_clients,
        time_window=time_window,
        batch_size=batch_size,
        min_frames=10000,
        train_ratio=0.8,
        val_ratio=val_ratio,
        legacy_migration=legacy_behavior,
    )

    client_community = data_loader.get_all_client_communities()
    comm_a_count = sum(1 for v in client_community.values() if v == 'A')
    comm_b_count = sum(1 for v in client_community.values() if v == 'B')
    print(f"SC2 data loaded: {num_clients} clients (A: {comm_a_count}, B: {comm_b_count})")

    model_config = {
        'input_channels': 1,
        'num_classes': 2,
        'input_height': time_window,
        'input_width': 20,
        'dropout': 0.3,
    }
    model_class = CNN2D if model_name == 'CNN2D' else CNN2DSmall

    migration_interval = 2
    num_migrations = 1

    def fresh_loader():
        """每个变体独立数据快照；legacy 模式退回共享 loader。"""
        return data_loader if legacy_behavior else data_loader.clone()

    def prepare_algo(algo):
        algo.max_batches_per_client = max_batches
        algo.eval_interval = eval_interval
        return algo

    results = {}

    print("\n[2/5] Running ST-SL (Full)...")
    stsl_full = prepare_algo(STSLAlgorithm(
        model_class=model_class,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=2,
        num_clients=num_clients,
        branch_factor=3,
        tree_depth=4,
        ctme_interval=5,
        similarity_threshold=0.8,
        fusion_ratio=0.5,
        enable_ctme=True,
    ))
    history_full, summary_full = run_variant_with_sc2_migration(
        stsl_full, fresh_loader(), num_rounds, migration_interval, num_migrations,
        variant_name='ST-SL (Full)', eval_interval=eval_interval,
    )
    results['ST-SL (Full)'] = {'history': history_full, **summary_full}

    print("\n[3/5] Running ST-SL w/o CTME...")
    stsl_no_ctme = prepare_algo(STSLWithoutCTME(
        model_class=model_class,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=2,
        num_clients=num_clients,
        branch_factor=3,
        tree_depth=4,
    ))
    history_no_ctme, summary_no_ctme = run_variant_with_sc2_migration(
        stsl_no_ctme, fresh_loader(), num_rounds, migration_interval, num_migrations,
        variant_name='ST-SL w/o CTME', eval_interval=eval_interval,
    )
    results['ST-SL w/o CTME'] = {'history': history_no_ctme, **summary_no_ctme}

    print("\n[4/5] Running ST-SL w/o Dynamic Tree...")
    stsl_no_tree = prepare_algo(STSLWithoutDynamicTree(
        model_class=model_class,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=2,
        num_clients=num_clients,
        ctme_interval=5,
        similarity_threshold=0.8,
        fusion_ratio=0.5,
    ))
    history_no_tree, summary_no_tree = run_variant_with_sc2_migration(
        stsl_no_tree, fresh_loader(), num_rounds, migration_interval, num_migrations,
        variant_name='ST-SL w/o Tree', eval_interval=eval_interval,
    )
    results['ST-SL w/o Tree'] = {'history': history_no_tree, **summary_no_tree}

    print("\n[5/5] Running ST-SL w/o Migration Handling...")
    stsl_no_migration = prepare_algo(STSLWithoutMigrationHandling(
        model_class=model_class,
        model_config=model_config,
        device=device,
        learning_rate=0.01,
        local_epochs=2,
        num_clients=num_clients,
        branch_factor=3,
        tree_depth=4,
        ctme_interval=5,
        similarity_threshold=0.8,
        fusion_ratio=0.5,
    ))
    history_no_migration, summary_no_migration = run_variant_with_sc2_migration(
        stsl_no_migration, fresh_loader(), num_rounds, migration_interval, num_migrations,
        variant_name='ST-SL w/o Migration Handling', eval_interval=eval_interval,
    )
    results['ST-SL w/o Migration Handling'] = {
        'history': history_no_migration, **summary_no_migration
    }

    print("\n" + "=" * 70)
    print("Ablation summary (report test, selection on validation)")
    print("=" * 70)
    for name in VARIANT_NAMES:
        item = results[name]
        print(f"{name:32s} Test Acc={item['final_acc']:.4f}  F1={item['final_f1']:.4f}  "
              f"Best Val Acc={item['best_val_acc']:.4f}  "
              f"Converged={item['convergence_round']}")

    return results


def analyze_ablation_results(results):
    """分析消融实验结果（test 为报告值，validation 为选择值）。"""
    print("\n" + "=" * 70)
    print("Ablation Study Results Analysis")
    print("=" * 70)

    baseline_acc = results['ST-SL (Full)']['final_acc']
    baseline_f1 = results['ST-SL (Full)']['final_f1']

    print(f"\nBaseline (ST-SL Full): Test Acc={baseline_acc:.4f}, F1={baseline_f1:.4f}")
    print("-" * 70)

    variants = ['ST-SL w/o CTME', 'ST-SL w/o Tree', 'ST-SL w/o Migration Handling']

    for variant in variants:
        acc = results[variant]['final_acc']
        f1 = results[variant]['final_f1']
        print(f"\n{variant}:")
        print(f"  Test Acc: {acc:.4f} (Δ = {acc - baseline_acc:+.4f})")
        print(f"  Test F1:  {f1:.4f} (Δ = {f1 - baseline_f1:+.4f})")
        print(f"  Best Val Acc: {results[variant]['best_val_acc']:.4f}, "
              f"Converged: {results[variant]['convergence_round']}")

    contributions = {}
    for variant, key in [('ST-SL w/o CTME', 'ctme'),
                         ('ST-SL w/o Tree', 'tree'),
                         ('ST-SL w/o Migration Handling', 'migration')]:
        contributions[key] = {
            'acc': baseline_acc - results[variant]['final_acc'],
            'f1': baseline_f1 - results[variant]['final_f1'],
        }

    print("\nComponent contribution (Full - variant, test set):")
    for key, value in contributions.items():
        print(f"  {key:10s} Acc {value['acc']:+.4f}, F1 {value['f1']:+.4f}")

    return contributions


def save_ablation_results(results, output_dir='results/ablation_study_sc2'):
    """保存消融实验结果（CSV + 图）。"""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/tables", exist_ok=True)
    os.makedirs(f"{output_dir}/figures", exist_ok=True)

    table_data = []
    for name in VARIANT_NAMES:
        data = results[name]
        table_data.append({
            'Algorithm': name,
            'Test Accuracy': f"{data['final_acc']:.4f}",
            'Test F1': f"{data['final_f1']:.4f}",
            'Best Val Accuracy': f"{data['best_val_acc']:.4f}",
            'Convergence Round': data['convergence_round'],
        })

    pd.DataFrame(table_data).to_csv(
        f"{output_dir}/tables/ablation_comparison.csv", index=False
    )
    print(f"\nSaved comparison table to {output_dir}/tables/ablation_comparison.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name in VARIANT_NAMES:
        hist = results[name]['history']
        axes[0].plot(hist['rounds'], hist['accuracy'], marker='o', label=name, linewidth=2)
        axes[1].plot(hist['rounds'], hist['f1'], marker='s', label=name, linewidth=2)

    axes[0].set_xlabel('Round')
    axes[0].set_ylabel('Validation Accuracy')
    axes[0].set_title('Ablation Study on SC2: Validation Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Round')
    axes[1].set_ylabel('Validation F1')
    axes[1].set_title('Ablation Study on SC2: Validation F1')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figures/ablation_curves.png", dpi=300, bbox_inches='tight')
    print(f"Saved curves to {output_dir}/figures/ablation_curves.png")

    fig, ax = plt.subplots(figsize=(12, 6))
    accuracies = [results[name]['final_acc'] for name in VARIANT_NAMES]
    f1_scores = [results[name]['final_f1'] for name in VARIANT_NAMES]

    x = np.arange(len(VARIANT_NAMES))
    width = 0.35
    bars1 = ax.bar(x - width / 2, accuracies, width, label='Test Accuracy', alpha=0.8)
    bars2 = ax.bar(x + width / 2, f1_scores, width, label='Test F1', alpha=0.8)

    ax.set_xlabel('Algorithm Variant')
    ax.set_ylabel('Score')
    ax.set_title('ST-SL Ablation Study on DARPA SC2 (Val selection / Test report)')
    ax.set_xticks(x)
    ax.set_xticklabels(VARIANT_NAMES, rotation=15, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for bars in (bars1, bars2):
        for bar in bars:
            ax.annotate(f'{bar.get_height():.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figures/ablation_bar_chart.png", dpi=300, bbox_inches='tight')
    print(f"Saved bar chart to {output_dir}/figures/ablation_bar_chart.png")
    plt.close('all')


def main():
    parser = argparse.ArgumentParser(description="ST-SL Ablation Study on DARPA SC2 Dataset")
    parser.add_argument('--sc2_data_path', type=str, required=True,
                        help='Path to the DARPA SC2 pickle dataset file')
    parser.add_argument('--num_rounds', type=int, default=30,
                        help='Max training rounds (default: 30)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--model', type=str, default='CNN2DSmall',
                        choices=['CNN2D', 'CNN2DSmall'],
                        help='CPU default: CNN2DSmall; use CNN2D on GPU')
    parser.add_argument('--max_batches', type=int, default=None,
                        help='Max batches per client per round; None = full epoch')
    parser.add_argument('--eval_interval', type=int, default=1,
                        help='Evaluation interval (default: every round)')
    parser.add_argument('--val_ratio', type=float, default=0.2,
                        help='Validation ratio inside each client train split')
    parser.add_argument('--legacy_behavior', action='store_true',
                        help='复现旧行为：迁移改 test，且四个变体共享同一个 loader')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    results = run_ablation_experiment(
        num_rounds=args.num_rounds,
        device=device,
        seed=args.seed,
        sc2_data_path=args.sc2_data_path,
        legacy_behavior=args.legacy_behavior,
        max_batches=args.max_batches,
        eval_interval=args.eval_interval,
        val_ratio=args.val_ratio,
        model_name=args.model,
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
