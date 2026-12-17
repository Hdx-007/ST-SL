"""单个随机种子的实验入口（供 run_experiments.py 以独立进程调用）。"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from experiments.section_3_3_1 import CrossRegionExperiment


def _json_default(obj):
    if hasattr(obj, 'item'):
        return obj.item()
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    return str(obj)


def run_main(args, seed, out_dir):
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    experiment = CrossRegionExperiment(
        num_clients=50,
        num_rounds=args.num_rounds,
        local_epochs=args.local_epochs,
        learning_rate=0.01,
        batch_size=32,
        device=device,
        results_dir=os.path.join(out_dir, 'main_figures'),
        time_window=60,
        data_mode=args.data,
        sc2_data_path=args.sc2_data_path if args.data == 'sc2' else None,
        model_name=args.model,
        val_ratio=args.val_ratio,
        max_batches_per_client=args.max_batches,
        eval_interval=args.eval_interval,
        legacy_behavior=args.legacy_behavior,
        seed=seed,
    )
    results, histories = experiment.run_all()
    payload = {
        'seed': seed,
        'config': {
            'data': args.data,
            'num_rounds': args.num_rounds,
            'local_epochs': args.local_epochs,
            'model': args.model,
            'val_ratio': args.val_ratio,
            'max_batches_per_client': args.max_batches,
            'eval_interval': args.eval_interval,
            'legacy_behavior': args.legacy_behavior,
        },
        'results': results,
        'histories': histories,
    }
    path = os.path.join(out_dir, 'main.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)
    print(f"[seed {seed}] main results saved to {path}")
    return payload


def run_ablation(args, seed, out_dir):
    from experiments.ablation_study_sc2 import run_ablation_experiment

    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    results = run_ablation_experiment(
        num_rounds=args.num_rounds,
        device=device,
        seed=seed,
        sc2_data_path=args.sc2_data_path,
        legacy_behavior=args.legacy_behavior,
        max_batches=args.max_batches,
        eval_interval=args.eval_interval,
        val_ratio=args.val_ratio,
        model_name=args.model,
    )
    if results is None:
        return None
    payload = {
        'seed': seed,
        'config': {
            'num_rounds': args.num_rounds,
            'model': args.model,
            'val_ratio': args.val_ratio,
            'max_batches_per_client': args.max_batches,
            'eval_interval': args.eval_interval,
            'legacy_behavior': args.legacy_behavior,
        },
        'results': results,
    }
    path = os.path.join(out_dir, 'ablation.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)
    print(f"[seed {seed}] ablation results saved to {path}")
    return payload


def main():
    parser = argparse.ArgumentParser(description='Run one seed of Section 3.3.1 + ablation')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--data', type=str, default='sc2', choices=['sc2', 'synthetic'])
    parser.add_argument('--sc2_data_path', type=str, default=None)
    parser.add_argument('--num_rounds', type=int, default=30)
    parser.add_argument('--local_epochs', type=int, default=2)
    parser.add_argument('--model', type=str, default='CNN2DSmall',
                        choices=['CNN2D', 'CNN2DSmall'])
    parser.add_argument('--max_batches', type=int, default=None)
    parser.add_argument('--eval_interval', type=int, default=1)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--legacy_behavior', action='store_true')
    parser.add_argument('--out_dir', type=str, required=True)
    parser.add_argument('--skip_main', action='store_true')
    parser.add_argument('--skip_ablation', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    out_dir = os.path.join(args.out_dir, f'seed_{args.seed}')
    os.makedirs(out_dir, exist_ok=True)

    if not args.skip_main:
        run_main(args, args.seed, out_dir)
    if not args.skip_ablation and args.data == 'sc2':
        run_ablation(args, args.seed, out_dir)


if __name__ == '__main__':
    main()
