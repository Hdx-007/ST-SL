"""按团队口径跑 3 个种子并汇总 mean±std。

每个种子在独立子进程中运行，拥有独立数据快照；主实验（5 个算法）与
消融（4 个变体）都跑完后，汇总为 summary.csv / summary.json。
"""
import os
import sys
import json
import argparse
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

MAIN_ITEMS = ['CNN2D', 'FL', 'SL', 'HFL', 'ST-SL']
MAIN_METRICS = [
    'final_accuracy', 'final_f1', 'best_accuracy', 'final_val_accuracy',
    'convergence_round', 'rounds_run', 'comm_cost_gb', 'model_params',
    'model_size_mb',
]
ABLATION_ITEMS = [
    'ST-SL (Full)', 'ST-SL w/o CTME', 'ST-SL w/o Tree',
    'ST-SL w/o Migration Handling',
]
ABLATION_METRICS = [
    'final_acc', 'final_f1', 'best_val_acc', 'final_val_acc',
    'convergence_round', 'rounds_run',
]


def _mean_std(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float('nan'), float('nan')
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def _aggregate(payloads, items, metrics, experiment):
    rows = []
    for item in items:
        for metric in metrics:
            values = []
            for payload in payloads:
                entry = payload.get('results', {}).get(item)
                if entry is not None and metric in entry:
                    values.append(entry[metric])
            mean, std = _mean_std(values)
            rows.append({
                'experiment': experiment,
                'item': item,
                'metric': metric,
                'mean': mean,
                'std': std,
                'n': len(values),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description='Run seeds 42/43/44 and aggregate mean±std')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--data', type=str, default='sc2', choices=['sc2', 'synthetic'])
    parser.add_argument('--sc2_data_path', type=str, default=None)
    parser.add_argument('--num_rounds', type=int, default=30)
    parser.add_argument('--local_epochs', type=int, default=2)
    parser.add_argument('--model', type=str, default='CNN2DSmall',
                        choices=['CNN2D', 'CNN2DSmall'])
    parser.add_argument('--max_batches', type=int, default=None)
    parser.add_argument('--eval_interval', type=int, default=1)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--out_dir', type=str, default=None)
    parser.add_argument('--legacy_behavior', action='store_true')
    parser.add_argument('--skip_ablation', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    if args.data == 'sc2' and not args.sc2_data_path:
        parser.error('--sc2_data_path is required when --data sc2')

    out_dir = args.out_dir or os.path.join(
        'results', f"team_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(out_dir, exist_ok=True)

    env = os.environ.copy()
    env['MPLBACKEND'] = 'Agg'
    env['PYTHONPATH'] = REPO_ROOT + os.pathsep + env.get('PYTHONPATH', '')

    failed = []
    for seed in args.seeds:
        cmd = [
            sys.executable, '-m', 'experiments.run_seed',
            '--seed', str(seed),
            '--data', args.data,
            '--num_rounds', str(args.num_rounds),
            '--local_epochs', str(args.local_epochs),
            '--model', args.model,
            '--eval_interval', str(args.eval_interval),
            '--val_ratio', str(args.val_ratio),
            '--out_dir', out_dir,
        ]
        if args.sc2_data_path:
            cmd.extend(['--sc2_data_path', args.sc2_data_path])
        if args.max_batches is not None:
            cmd.extend(['--max_batches', str(args.max_batches)])
        if args.legacy_behavior:
            cmd.append('--legacy_behavior')
        if args.skip_ablation:
            cmd.append('--skip_ablation')
        if args.cpu:
            cmd.append('--cpu')

        print(f'\n===== Running seed {seed} =====')
        result = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
        if result.returncode != 0:
            print(f'[ERROR] seed {seed} failed with code {result.returncode}')
            failed.append(seed)

    main_payloads = []
    ablation_payloads = []
    for seed in args.seeds:
        seed_dir = os.path.join(out_dir, f'seed_{seed}')
        main_path = os.path.join(seed_dir, 'main.json')
        ablation_path = os.path.join(seed_dir, 'ablation.json')
        if os.path.exists(main_path):
            with open(main_path, encoding='utf-8') as f:
                main_payloads.append(json.load(f))
        if os.path.exists(ablation_path):
            with open(ablation_path, encoding='utf-8') as f:
                ablation_payloads.append(json.load(f))

    rows = _aggregate(main_payloads, MAIN_ITEMS, MAIN_METRICS, 'main')
    if ablation_payloads:
        rows.extend(_aggregate(ablation_payloads, ABLATION_ITEMS,
                               ABLATION_METRICS, 'ablation'))

    summary = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, 'summary.csv')
    summary.to_csv(csv_path, index=False)

    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'seeds_requested': args.seeds,
            'seeds_completed_main': [p['seed'] for p in main_payloads],
            'seeds_completed_ablation': [p['seed'] for p in ablation_payloads],
            'failed_seeds': failed,
            'config': {
                'data': args.data,
                'model': args.model,
                'num_rounds': args.num_rounds,
                'local_epochs': args.local_epochs,
                'max_batches_per_client': args.max_batches,
                'eval_interval': args.eval_interval,
                'val_ratio': args.val_ratio,
                'legacy_behavior': args.legacy_behavior,
            },
            'rows': rows,
        }, f, indent=2, ensure_ascii=False)

    print('\n' + '=' * 70)
    print('Aggregated summary (mean ± std)')
    print('=' * 70)
    for _, row in summary.iterrows():
        print(f"{row['experiment']:8s} {row['item']:32s} {row['metric']:20s} "
              f"{row['mean']:.4f} ± {row['std']:.4f} (n={row['n']})")
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {os.path.join(out_dir, 'summary.json')}")


if __name__ == '__main__':
    main()
