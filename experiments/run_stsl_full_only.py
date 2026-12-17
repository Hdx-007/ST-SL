"""
只运行 ST-SL (Full) 变体的最小化实验脚本
默认保存到 results/stsl_full_only/seed_<seed>/，不会覆盖历史 JSON
"""
import argparse
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import random

from experiments.ablation_study_sc2 import (
    run_variant_with_sc2_migration,
    SC2FederatedDataLoader,
    CNN2D,
    CNN2DSmall,
    STSLAlgorithm,
)


def run_stsl_full_only(num_rounds=30, device='cuda', seed=42,
                       sc2_data_path=None, output_dir='results/stsl_full_only',
                       legacy_behavior=False, max_batches=None,
                       eval_interval=1, val_ratio=0.2, model_name='CNN2DSmall'):
    """只运行 ST-SL (Full) 变体，保存结果。"""
    # 种子设置（与主实验和消融实验对齐）
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("=" * 70)
    print("ST-SL (Full) Only Experiment")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Rounds: {num_rounds}")
    print(f"Seed: {seed}")
    print(f"Output dir: {output_dir}")

    if not os.path.exists(sc2_data_path):
        print(f"\nError: SC2 data file not found at {sc2_data_path}")
        return None

    time_window = 60
    num_clients = 50
    batch_size = 32

    print("\n[1/2] Loading DARPA SC2 dataset...")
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
        'dropout': 0.3
    }

    migration_interval = 2
    num_migrations = 1

    print("\n[2/2] Running ST-SL (Full)...")
    model_class = CNN2D if model_name == 'CNN2D' else CNN2DSmall
    stsl_full = STSLAlgorithm(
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
    )
    stsl_full.max_batches_per_client = max_batches
    stsl_full.eval_interval = eval_interval

    history, summary = run_variant_with_sc2_migration(
        stsl_full, data_loader, num_rounds, migration_interval, num_migrations,
        variant_name='ST-SL (Full)', eval_interval=eval_interval,
    )

    print(f"\nST-SL (Full) - Test Acc: {summary['final_acc']:.4f}, "
          f"F1: {summary['final_f1']:.4f}")
    print(f"ST-SL (Full) - Tree Stats: {stsl_full.get_tree_stats()}")
    print(f"ST-SL (Full) - CTME Stats: {stsl_full.get_ctme_stats()}")

    os.makedirs(output_dir, exist_ok=True)
    result = {
        **summary,
        'history': history,
        'seed': seed,
        'config': {
            'num_rounds': num_rounds,
            'local_epochs': 2,
            'num_migrations_per_direction': num_migrations,
            'migration_interval': migration_interval,
            'val_ratio': val_ratio,
            'max_batches_per_client': max_batches,
            'eval_interval': eval_interval,
            'model': model_name,
            'legacy_behavior': legacy_behavior,
        },
    }
    result_path = os.path.join(output_dir, 'stsl_full_result.json')
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=float)
    print(f"\nResult saved to {result_path}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Run ST-SL (Full) only")
    parser.add_argument(
        '--sc2_data_path', type=str, default=None, required=True,
        help='Path to the DARPA SC2 pickle dataset file'
    )
    parser.add_argument(
        '--output_dir', type=str, default=None,
        help='Directory to save the result (default: results/stsl_full_only/seed_<seed>)'
    )
    parser.add_argument(
        '--num_rounds', type=int, default=30,
        help='Number of training rounds'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--model', type=str, default='CNN2DSmall',
        choices=['CNN2D', 'CNN2DSmall'],
        help='Local model'
    )
    parser.add_argument(
        '--max_batches', type=int, default=None,
        help='Max batches per client per round; None = full epoch'
    )
    parser.add_argument(
        '--eval_interval', type=int, default=1,
        help='Evaluation interval'
    )
    parser.add_argument(
        '--val_ratio', type=float, default=0.2,
        help='Validation ratio inside the train split'
    )
    parser.add_argument(
        '--legacy_behavior', action='store_true',
        help='复现旧行为：迁移改 test'
    )
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    output_dir = args.output_dir or os.path.join(
        'results', 'stsl_full_only', f'seed_{args.seed}'
    )
    run_stsl_full_only(
        num_rounds=args.num_rounds,
        device=device,
        seed=args.seed,
        sc2_data_path=args.sc2_data_path,
        output_dir=output_dir,
        legacy_behavior=args.legacy_behavior,
        max_batches=args.max_batches,
        eval_interval=args.eval_interval,
        val_ratio=args.val_ratio,
        model_name=args.model,
    )

    print("\n" + "=" * 70)
    print("ST-SL (Full) Only Experiment Completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
