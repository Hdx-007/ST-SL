"""第四章 pilot：事件驱动的时间线数据。

每个 client 拥有一条连续的训练时间线和一条独立的测试时间线；
事件以 {type, region, start, end, intensity} 描述，只改变数据分布，
标签仍由 TimeSeriesDataset 的“下一秒强度 > 0.3”规则生成。
训练事件与测试事件位于不同时间线且时间区间不重叠，避免泄漏。
"""
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
from torch.utils.data import DataLoader

from data.feature_types import FeatureTypes
from data.synthetic_generator import SyntheticDataGenerator, TimeSeriesDataset


@dataclass
class EventSpec:
    event_type: str
    region: str
    start: int
    end: int
    intensity: float
    split: str

    def to_dict(self):
        return asdict(self)


class EventTimelineLoader:
    """按轮返回 train/val/test 时间窗的事件时间线加载器。"""

    # 训练时间线：pre / event / post 三个阶段的起点
    TRAIN_PHASES = {'pre': 0, 'event': 700, 'post': 1400}
    PHASE_LEN = 560
    # 测试时间线：每个阶段固定窗口（与训练事件时间不重叠）
    TEST_WINDOWS = {'pre': (0, 200), 'event': (400, 600), 'post': (700, 900)}
    ROUND_BLOCK = 140

    def __init__(self, num_clients=20, region_a_ratio=0.5, time_window=60,
                 batch_size=32, intensity=0.4, event_region='A',
                 rounds=12, seed=42):
        self.num_clients = num_clients
        self.time_window = time_window
        self.batch_size = batch_size
        self.intensity = float(intensity)
        self.event_region = event_region
        self.rounds = rounds
        self.seed = seed

        self.rounds_per_phase = rounds // 3
        if self.rounds_per_phase * 3 != rounds:
            raise ValueError('rounds must be divisible by 3')
        self.block = self.ROUND_BLOCK
        self.half_block = self.block // 2

        n_a = int(num_clients * region_a_ratio)
        self.client_ids = list(range(num_clients))
        self.client_regions = {cid: ('A' if cid < n_a else 'B') for cid in self.client_ids}

        # A 用低活动基线，B 用高活动基线；这样 A 的强度突增会真正改变标签分布
        self.region_feature = {
            'A': FeatureTypes.LOW_ACTIVITY_SHORT,
            'B': FeatureTypes.HIGH_ACTIVITY_SHORT,
        }

        self.train_sequences: Dict[int, np.ndarray] = {}
        self.test_sequences: Dict[int, np.ndarray] = {}
        for cid in self.client_ids:
            region = self.client_regions[cid]
            feature = self.region_feature[region]
            gen_train = SyntheticDataGenerator(
                time_window=time_window, freq_bins=10,
                random_seed=seed * 1000 + cid,
            )
            seq_train = gen_train.generate_continuous_sequence(feature, 1960)
            gen_test = SyntheticDataGenerator(
                time_window=time_window, freq_bins=10,
                random_seed=seed * 1000 + cid + 50000,
            )
            seq_test = gen_test.generate_continuous_sequence(feature, 900)
            self.train_sequences[cid] = seq_train
            self.test_sequences[cid] = seq_test

        self.events: List[EventSpec] = [
            EventSpec('occupancy_burst', event_region, 700, 1260,
                      self.intensity, 'train'),
            EventSpec('occupancy_burst', event_region, 400, 600,
                      self.intensity, 'test'),
        ]
        self._apply_events()

    def _apply_events(self):
        for event in self.events:
            if event.intensity <= 0:
                continue
            targets = [cid for cid in self.client_ids
                       if self.client_regions[cid] == event.region]
            source = self.train_sequences if event.split == 'train' else self.test_sequences
            for cid in targets:
                seq = source[cid]
                burst = np.random.normal(
                    0.88, 0.04, (event.end - event.start, 1, seq.shape[2])
                )
                seq[event.start:event.end] = (
                    (1 - event.intensity) * seq[event.start:event.end]
                    + event.intensity * burst
                )
                np.clip(seq, 0, 1, out=seq)

    def phase_of(self, round_idx: int) -> str:
        if round_idx <= self.rounds_per_phase:
            return 'pre'
        if round_idx <= 2 * self.rounds_per_phase:
            return 'event'
        return 'post'

    def _train_window(self, round_idx: int):
        phase = self.phase_of(round_idx)
        offset = (round_idx - 1) % self.rounds_per_phase
        start = self.TRAIN_PHASES[phase] + offset * self.block
        return start, start + self.half_block, start + self.block

    def _client_loader(self, sequence, start, end, cid, shuffle):
        slice_ = sequence[start:end]
        dataset = TimeSeriesDataset([(cid, slice_)], self.time_window)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle)

    def get_client_train_loader(self, round_idx, client_id):
        start, _, _ = self._train_window(round_idx)
        return self._client_loader(
            self.train_sequences[client_id], start, start + self.half_block,
            client_id, shuffle=True,
        )

    def get_client_val_loader(self, round_idx, client_id):
        _, val_start, _ = self._train_window(round_idx)
        return self._client_loader(
            self.train_sequences[client_id], val_start, val_start + self.half_block,
            client_id, shuffle=False,
        )

    def get_client_test_loader(self, round_idx, client_id):
        phase = self.phase_of(round_idx)
        start, end = self.TEST_WINDOWS[phase]
        return self._client_loader(
            self.test_sequences[client_id], start, end, client_id, shuffle=False,
        )

    def get_phase_sequences(self, phase: str, region: Optional[str] = None,
                            limit_clients: Optional[int] = None):
        """返回用于离线训练模型池的阶段序列 [(cid, seq), ...]。"""
        start = self.TRAIN_PHASES[phase]
        end = start + self.PHASE_LEN
        clients = [cid for cid in self.client_ids
                   if region is None or self.client_regions[cid] == region]
        if limit_clients is not None:
            clients = clients[:limit_clients]
        return [(cid, self.train_sequences[cid][start:end]) for cid in clients]

    def event_table(self):
        return [event.to_dict() for event in self.events]
