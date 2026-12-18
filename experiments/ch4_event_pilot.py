"""第四章最小闭环 pilot：事件驱动 + 模型池 + 切换。

不改变 3.3.1 的训练流程，只在数据层注入事件、在模型层增加模型池。
运行：
  python -m experiments.ch4_event_pilot --seed 42 --intensities 0.2 0.4 0.6
"""
import argparse
import copy
import json
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from algorithms.ch4.model_bank import ModelBank
from algorithms.stsl.ctme import CTMEMechanism
from data.event_timeline import EventTimelineLoader
from data.synthetic_generator import TimeSeriesDataset
from models.cnn2d import CNN2DSmall

MODEL_CONFIG = {
    'input_channels': 1,
    'num_classes': 2,
    'input_height': 60,
    'input_width': 10,
    'dropout': 0.3,
}
MAIN_METHODS = ['fixed', 'finetune', 'passive_ctme', 'event_driven']
ABLATIONS = ['no_event', 'no_retrieval', 'no_preload']


def evaluate_model(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for data, target in loader:
            output = model(data)
            preds.extend(output.argmax(dim=1).cpu().numpy())
            targets.extend(target.cpu().numpy())
    if not targets:
        return 0.0, 0.0
    acc = float(np.mean(np.array(preds) == np.array(targets)))
    f1 = float(f1_score(targets, preds, average='weighted', zero_division=0))
    return acc, f1


def train_model(sequences, epochs=2, seed=42):
    torch.manual_seed(seed)
    model = CNN2DSmall(**MODEL_CONFIG)
    dataset = TimeSeriesDataset(sequences, time_window=60)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for data, target in loader:
            optimizer.zero_grad()
            loss = criterion(model(data), target)
            loss.backward()
            optimizer.step()
    return model


class PilotRunner:
    def __init__(self, loader, bank, method, seed=42, device='cpu'):
        self.loader = loader
        self.bank = bank
        self.method = method
        self.seed = seed
        self.device = device
        torch.manual_seed(seed)
        self.model = bank.new_model()
        bank.load_into('baseline', self.model)
        self.ctme = CTMEMechanism(interval=2, similarity_threshold=0.8,
                                  fusion_ratio=0.5, device=device)
        self.prev_state = None
        self.ref_all = None
        self.ref_a = None
        self.ref_b = None
        self.in_event = False
        self.pending_key = None
        self.switches = 0
        self.false_switches = 0
        self.recovery_switches = 0
        self.ctme_calls = 0

        self.use_event = method != 'no_event'
        self.use_retrieval = method != 'no_retrieval'
        self.preload = method != 'no_preload'
        self.event_method = method in (
            'event_driven', 'no_event', 'no_retrieval', 'no_preload'
        )

    def _local_train(self, model, loader):
        model.train()
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        criterion = nn.CrossEntropyLoss()
        for _ in range(2):
            for data, target in loader:
                optimizer.zero_grad()
                loss = criterion(model(data), target)
                loss.backward()
                optimizer.step()

    def _fedavg_round(self, round_idx):
        base_state = copy.deepcopy(self.model.state_dict())
        states, weights = [], []
        for cid in self.loader.client_ids:
            model = self.bank.new_model()
            model.load_state_dict(base_state)
            train_loader = self.loader.get_client_train_loader(round_idx, cid)
            self._local_train(model, train_loader)
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            weights.append(len(train_loader.dataset))
        total = sum(weights)
        averaged = {}
        for key in states[0]:
            averaged[key] = sum(
                state[key] * (weight / total)
                for state, weight in zip(states, weights)
            )
        self.model.load_state_dict(averaged)

    def _eval(self, round_idx, split, region=None):
        clients = [cid for cid in self.loader.client_ids
                   if region is None or self.loader.client_regions[cid] == region]
        accs, f1s = [], []
        for cid in clients:
            if split == 'val':
                loader = self.loader.get_client_val_loader(round_idx, cid)
            else:
                loader = self.loader.get_client_test_loader(round_idx, cid)
            acc, f1 = evaluate_model(self.model, loader)
            accs.append(acc)
            f1s.append(f1)
        return float(np.mean(accs)), float(np.mean(f1s))

    def _ctme_fallback(self):
        state = self.model.state_dict()
        if self.prev_state is not None:
            similarity = self.ctme.compute_model_similarity(state, self.prev_state)
            if similarity >= self.ctme.similarity_threshold:
                fused = self.ctme.fuse_models(state, self.prev_state,
                                              ratio=self.ctme.fusion_ratio)
                self.model.load_state_dict(fused)
                self.ctme_calls += 1
        self.prev_state = {k: v.detach().clone() for k, v in state.items()}

    def _retrieve(self, round_idx, current_f1, region='A'):
        keys = self.bank.candidates('occupancy_burst', region)
        best_key, best_f1 = None, -1.0
        for key in keys:
            candidate = self.bank.new_model()
            self.bank.load_into(key, candidate)
            # 用 region 内所有 client 的验证集平均分，避免单 client 偶然性
            scores = []
            for cid in self.loader.client_ids:
                if self.loader.client_regions[cid] != region:
                    continue
                scores.append(evaluate_model(
                    candidate, self.loader.get_client_val_loader(round_idx, cid)
                )[1])
            f1 = float(np.mean(scores)) if scores else 0.0
            if f1 > best_f1:
                best_key, best_f1 = key, f1
        confidence = best_f1 - current_f1
        return best_key, best_f1, confidence

    def _apply_switch(self, key):
        self.bank.load_into(key, self.model)
        self.switches += 1

    def run(self):
        q = self.loader.rounds_per_phase
        records = []
        for round_idx in range(1, self.loader.rounds + 1):
            phase = self.loader.phase_of(round_idx)
            switched = False
            used_ctme = False
            confidence = 0.0

            # 延迟预加载：上一轮检索成功，本轮生效
            if self.pending_key is not None:
                self._apply_switch(self.pending_key)
                self.pending_key = None
                switched = True
                if phase != 'event':
                    self.false_switches += 1

            if self.method != 'fixed':
                self._fedavg_round(round_idx)

            val_all = self._eval(round_idx, 'val')
            _, val_a = self._eval(round_idx, 'val', 'A')
            _, val_b = self._eval(round_idx, 'val', 'B')

            if round_idx == 2:
                self.ref_all = float(np.mean([r['val_all'] for r in records] + [val_all[1]]))
                self.ref_a = float(np.mean([r['val_a'] for r in records] + [val_a]))
                self.ref_b = float(np.mean([r['val_b'] for r in records] + [val_b]))

            # 事件结束：检测到恢复后切回 baseline
            if (self.event_method and self.in_event
                    and phase == 'post' and self.ref_all is not None
                    and val_all[1] >= self.ref_all - 0.02):
                self.bank.load_into('baseline', self.model)
                self.in_event = False
                self.recovery_switches += 1
                switched = True

            # 事件触发检索（只在验证集上判断）
            if (self.event_method and self.use_event
                    and not self.in_event and round_idx >= 3
                    and self.ref_all is not None):
                drop_a = self.ref_a - val_a
                drop_b = self.ref_b - val_b
                if drop_a > 0.08 and drop_a > drop_b + 0.03:
                    if self.use_retrieval:
                        key, best_f1, confidence = self._retrieve(
                            round_idx, val_a, 'A'
                        )
                        if key is not None and best_f1 >= 0.55 and confidence >= 0.02:
                            if self.preload:
                                self._apply_switch(key)
                                switched = True
                                self.in_event = True
                                if phase != 'event':
                                    self.false_switches += 1
                            else:
                                self.pending_key = key
                                self.in_event = True
                        else:
                            self._ctme_fallback()
                            used_ctme = True
                    else:
                        self._ctme_fallback()
                        used_ctme = True

            elif self.method == 'passive_ctme' and round_idx % 2 == 0:
                self._ctme_fallback()
                used_ctme = True

            test_all = self._eval(round_idx, 'test')
            _, test_a = self._eval(round_idx, 'test', 'A')
            _, test_b = self._eval(round_idx, 'test', 'B')

            records.append({
                'round': round_idx,
                'phase': phase,
                'val_all': val_all[1],
                'val_a': val_a,
                'val_b': val_b,
                'test_acc': test_all[0],
                'test_f1': test_all[1],
                'test_a_f1': test_a,
                'test_b_f1': test_b,
                'switched': switched,
                'switch_count': self.switches,
                'false_switch_count': self.false_switches,
                'recovery_switch_count': self.recovery_switches,
                'ctme_calls': self.ctme_calls,
                'retrieval_confidence': confidence,
                'in_event': self.in_event,
            })

        pre = [r['test_f1'] for r in records if r['phase'] == 'pre']
        event = [r['test_f1'] for r in records if r['phase'] == 'event']
        post = [r['test_f1'] for r in records if r['phase'] == 'post']
        pre_mean = float(np.mean(pre)) if pre else 0.0
        recovery = -1
        for r in records:
            if r['round'] > 2 * q and r['test_f1'] >= pre_mean - 0.02:
                recovery = r['round'] - 2 * q
                break

        summary = {
            'method': self.method,
            'pre_f1': pre_mean,
            'event_f1': float(np.mean(event)) if event else 0.0,
            'post_f1': float(np.mean(post)) if post else 0.0,
            'drop': pre_mean - (float(np.mean(event)) if event else 0.0),
            'recovery_rounds': recovery,
            'switches': self.switches,
            'false_switches': self.false_switches,
            'recovery_switches': self.recovery_switches,
            'ctme_calls': self.ctme_calls,
        }
        return {'summary': summary, 'rounds': records}


def build_bank(loader, intensity, seed=42, device='cpu'):
    bank = ModelBank(CNN2DSmall, MODEL_CONFIG, device)
    torch.manual_seed(seed)

    baseline_seqs = loader.get_phase_sequences('pre') + loader.get_phase_sequences('post')
    baseline = train_model(baseline_seqs, epochs=2, seed=seed)
    bank.add('baseline', baseline, {
        'key': 'baseline',
        'regime': 'baseline',
        'region': 'all',
        'event_type': 'none',
        'intensity': 0.0,
        'val_f1': None,
        'train_samples': len(TimeSeriesDataset(baseline_seqs, 60)),
    })
    q = loader.rounds_per_phase + 1
    base_scores = []
    for cid in loader.client_ids:
        base_scores.append(evaluate_model(
            baseline, loader.get_client_val_loader(1, cid)
        )[1])
    bank.entries['baseline']['metadata']['val_f1'] = (
        float(np.mean(base_scores)) if base_scores else 0.0
    )

    # event-A 模型
    event_a_seqs = loader.get_phase_sequences('event', region='A')
    model_a = train_model(event_a_seqs, epochs=2, seed=seed + 1)
    val_a = []
    for cid in loader.client_ids:
        if loader.client_regions[cid] == 'A':
            val_a.append(evaluate_model(
                model_a, loader.get_client_val_loader(q, cid)
            )[1])
    bank.add(f'event_A_{intensity}', model_a, {
        'key': f'event_A_{intensity}',
        'regime': 'event',
        'region': 'A',
        'event_type': 'occupancy_burst',
        'intensity': intensity,
        'val_f1': float(np.mean(val_a)) if val_a else 0.0,
        'train_samples': len(TimeSeriesDataset(event_a_seqs, 60)),
    })

    # event-B 模型（B 区域同类型事件，作为检索干扰项）
    loader_b = EventTimelineLoader(
        num_clients=loader.num_clients,
        time_window=loader.time_window,
        batch_size=loader.batch_size,
        intensity=intensity,
        event_region='B',
        rounds=loader.rounds,
        seed=seed + 7,
    )
    event_b_seqs = loader_b.get_phase_sequences('event', region='B')
    model_b = train_model(event_b_seqs, epochs=2, seed=seed + 2)
    val_b = []
    for cid in loader_b.client_ids:
        if loader_b.client_regions[cid] == 'B':
            val_b.append(evaluate_model(
                model_b, loader_b.get_client_val_loader(q, cid)
            )[1])
    bank.add(f'event_B_{intensity}', model_b, {
        'key': f'event_B_{intensity}',
        'regime': 'event',
        'region': 'B',
        'event_type': 'occupancy_burst',
        'intensity': intensity,
        'val_f1': float(np.mean(val_b)) if val_b else 0.0,
        'train_samples': len(TimeSeriesDataset(event_b_seqs, 60)),
    })
    return bank


def run_pilot(seed=42, intensities=(0.2, 0.4, 0.6), num_clients=20,
              rounds=12, out_dir='results/ch4_event_pilot'):
    device = 'cpu'
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        'seed': seed,
        'config': {
            'num_clients': num_clients,
            'rounds': rounds,
            'intensities': list(intensities),
            'event_type': 'occupancy_burst',
            'regions': ['A', 'B'],
            'model': 'CNN2DSmall',
            'selection_split': 'validation',
        },
        'runs': {},
        'banks': {},
    }

    for intensity in intensities:
        loader = EventTimelineLoader(
            num_clients=num_clients, intensity=intensity,
            rounds=rounds, seed=seed,
        )
        bank = build_bank(loader, intensity, seed=seed)
        payload['banks'][str(intensity)] = bank.metadata()
        payload['runs'][str(intensity)] = {}

        for method in MAIN_METHODS + ABLATIONS:
            if method == 'no_event':
                run_loader = EventTimelineLoader(
                    num_clients=num_clients, intensity=0.0,
                    rounds=rounds, seed=seed,
                )
                run_bank = build_bank(run_loader, 0.0, seed=seed)
            else:
                run_loader, run_bank = loader, bank
            runner = PilotRunner(run_loader, run_bank, method, seed=seed, device=device)
            payload['runs'][str(intensity)][method] = runner.run()
            summary = payload['runs'][str(intensity)][method]['summary']
            print(f"[i={intensity}] {method:14s} pre={summary['pre_f1']:.3f} "
                  f"event={summary['event_f1']:.3f} post={summary['post_f1']:.3f} "
                  f"drop={summary['drop']:.3f} rec={summary['recovery_rounds']} "
                  f"sw={summary['switches']} false={summary['false_switches']}")

    with open(os.path.join(out_dir, f'pilot_seed{seed}.json'), 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    save_summary_csv(payload, out_dir)
    plot_curves(payload, out_dir)
    print(f"\nSaved to {out_dir}")
    return payload


def save_summary_csv(payload, out_dir):
    rows = []
    for intensity, methods in payload['runs'].items():
        for method, result in methods.items():
            rows.append({'intensity': intensity, **result['summary']})
    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir, 'pilot_summary.csv'), index=False
    )


def plot_curves(payload, out_dir):
    intensities = list(payload['runs'].keys())
    fig, axes = plt.subplots(1, len(intensities), figsize=(5 * len(intensities), 4),
                             sharey=True)
    if len(intensities) == 1:
        axes = [axes]
    for ax, intensity in zip(axes, intensities):
        runs = payload['runs'][intensity]
        for method in MAIN_METHODS:
            rounds = [r['round'] for r in runs[method]['rounds']]
            f1 = [r['test_f1'] for r in runs[method]['rounds']]
            ax.plot(rounds, f1, marker='o', markersize=3, label=method)
        ax.axvspan(4.5, 8.5, alpha=0.12, color='red', label='event phase')
        ax.set_title(f'intensity={intensity}')
        ax.set_xlabel('round')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('test F1')
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'curves_main.png'), dpi=200)
    plt.close(fig)

    intensity = intensities[-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    for method in ['event_driven'] + ABLATIONS:
        rounds = [r['round'] for r in payload['runs'][intensity][method]['rounds']]
        f1 = [r['test_f1'] for r in payload['runs'][intensity][method]['rounds']]
        ax.plot(rounds, f1, marker='o', markersize=3, label=method)
    ax.axvspan(4.5, 8.5, alpha=0.12, color='red', label='event phase')
    ax.set_title(f'ablations at intensity={intensity}')
    ax.set_xlabel('round')
    ax.set_ylabel('test F1')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'curves_ablation.png'), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Chapter 4 event-driven pilot')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--intensities', type=float, nargs='+',
                        default=[0.2, 0.4, 0.6])
    parser.add_argument('--clients', type=int, default=20)
    parser.add_argument('--rounds', type=int, default=12)
    parser.add_argument('--out_dir', type=str, default='results/ch4_event_pilot')
    args = parser.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    run_pilot(seed=args.seed, intensities=tuple(args.intensities),
              num_clients=args.clients, rounds=args.rounds, out_dir=args.out_dir)


if __name__ == '__main__':
    main()
