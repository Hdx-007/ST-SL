"""
DARPA SC2数据加载器
从scrimmage4_link_dataset.pickle加载284个link数据，
选取50个link作为客户端，按centerFreq中位数划分Community A/B，
支持时序预测（用过去60帧预测下一帧）和迁移模拟。

数据特征说明:
- features: (num_frames, 20) - [snr, mcs, centerFreq, bandwidth, psd x 16]
- labels: (num_frames,) - rxSuccess 0/1
"""
import pickle
import copy
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional


class SC2TimeSeriesDataset(Dataset):
    """
    DARPA SC2时序预测数据集

    用过去time_window帧预测下一帧的rxSuccess
    输入形状: (1, time_window, 20) - 兼容CNN2D模型
    标签: 下一帧的rxSuccess (0/1)
    """

    def __init__(self, frames: np.ndarray, labels: np.ndarray, time_window: int = 60):
        """
        Args:
            frames: (num_frames, 20) 特征数据
            labels: (num_frames,) 标签数据 (0/1)
            time_window: 时间窗口大小
        """
        self.time_window = time_window
        self.frames = torch.FloatTensor(frames)
        self.labels = torch.LongTensor(labels)

        # 有效样本数: num_frames - time_window
        self.num_samples = len(self.frames) - time_window
        if self.num_samples <= 0:
            raise ValueError(
                f"数据帧数({len(self.frames)})必须大于时间窗口({time_window})"
            )

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        Returns:
            sample: (1, time_window, 20) - 兼容CNN2D (input_channels=1)
            label: 标量, 下一帧的rxSuccess
        """
        # 取过去time_window帧作为输入
        window = self.frames[idx:idx + self.time_window]  # (time_window, 20)
        # 添加channel维度: (1, time_window, 20)
        sample = window.unsqueeze(0)
        # 标签是下一帧的rxSuccess
        label = self.labels[idx + self.time_window]
        return sample, label


class SC2FederatedDataLoader:
    """
    联邦学习数据加载器 - DARPA SC2数据集

    关键设计:
    - 从284个link中选取50个作为客户端（选择帧数>10000的link）
    - 按centerFreq中位数分为Community A（低频段）和Community B（高频段），各25个
    - 时序预测: 用过去60帧预测下一帧
    - 每个客户端前80%为训练数据，其中最后20%再切为 validation；后20%为 test
    - 迁移模拟: A->B 用 B 的统计量，B->A 用 A 的统计量；默认只改写 train/val
    """

    def __init__(
        self,
        data_path: str,
        num_clients: int = 50,
        time_window: int = 60,
        batch_size: int = 32,
        min_frames: int = 10000,
        train_ratio: float = 0.8,
        val_ratio: float = 0.2,
        legacy_migration: bool = False,
    ):
        """
        Args:
            data_path: pickle数据文件路径
            num_clients: 选取的客户端数量
            time_window: 时序窗口大小
            batch_size: 批次大小
            min_frames: 选取link的最小帧数阈值
            train_ratio: 训练集（含 validation）比例
            val_ratio: 训练集内部按时间切给 validation 的比例
            legacy_migration: 旧行为开关。True 时迁移同时改写 train/val/test，
                且两个方向都用 Community B 统计量（用于复现历史数字）
        """
        self.data_path = data_path
        self.num_clients = num_clients
        self.time_window = time_window
        self.batch_size = batch_size
        self.min_frames = min_frames
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.legacy_migration = legacy_migration

        # 加载数据并初始化
        self._load_and_prepare()

    def _load_and_prepare(self):
        """加载pickle数据并准备联邦学习客户端"""
        print(f"Loading SC2 data from: {self.data_path}")

        with open(self.data_path, 'rb') as f:
            all_links = pickle.load(f)

        print(f"Total links in dataset: {len(all_links)}")

        # all_links: list of (features_tensor, labels_tensor)
        # 筛选帧数 > min_frames 的link
        valid_links = []
        for i, (features, labels) in enumerate(all_links):
            num_frames = features.shape[0]
            if num_frames > self.min_frames:
                valid_links.append({
                    'index': i,
                    'features': features.numpy() if isinstance(features, torch.Tensor) else features,
                    'labels': labels.numpy() if isinstance(labels, torch.Tensor) else labels,
                    'num_frames': num_frames,
                })

        print(f"Valid links (frames > {self.min_frames}): {len(valid_links)}")

        if len(valid_links) < self.num_clients:
            print(f"Warning: only {len(valid_links)} valid links, reducing num_clients")
            self.num_clients = len(valid_links)

        # 计算每个link的centerFreq中位数（centerFreq是第3列，index=2）
        for link in valid_links:
            link['center_freq_median'] = np.median(link['features'][:, 2])

        # 按centerFreq中位数排序
        valid_links.sort(key=lambda x: x['center_freq_median'])

        # 选取num_clients个link，均匀分布
        # 从valid_links中等间距采样，确保频率多样性
        indices = np.linspace(0, len(valid_links) - 1, self.num_clients, dtype=int)
        selected_links = [valid_links[i] for i in indices]

        # 按centerFreq中位数划分Community A（低频段）和Community B（高频段）
        median_freq = np.median([link['center_freq_median'] for link in selected_links])

        community_a_links = [link for link in selected_links if link['center_freq_median'] <= median_freq]
        community_b_links = [link for link in selected_links if link['center_freq_median'] > median_freq]

        # 确保各25个（或尽可能均衡）
        half = self.num_clients // 2
        if len(community_a_links) > half:
            # 按centerFreq排序，取前half个
            community_a_links.sort(key=lambda x: x['center_freq_median'])
            community_a_links = community_a_links[:half]
        if len(community_b_links) > half:
            community_b_links.sort(key=lambda x: x['center_freq_median'])
            community_b_links = community_b_links[-half:]

        # 如果不够，从对方社区补充
        while len(community_a_links) < half and len(community_b_links) > half:
            community_a_links.append(community_b_links.pop(0))
        while len(community_b_links) < half and len(community_a_links) > half:
            community_b_links.append(community_a_links.pop(-1))

        print(f"Community A (low freq): {len(community_a_links)} clients")
        print(f"Community B (high freq): {len(community_b_links)} clients")

        # 计算两个Community的典型特征值（用于迁移模拟）
        self.community_a_stats = self._compute_community_stats(community_a_links, 'A')
        self.community_b_stats = self._compute_community_stats(community_b_links, 'B')

        # 创建客户端数据
        self.client_data = {}  # {client_id: {'train_frames', 'train_labels', 'test_frames', 'test_labels'}}
        self.client_ids = []
        self.client_community = {}

        # Community A: client_id 0 ~ len(community_a_links)-1
        for i, link in enumerate(community_a_links):
            client_id = i
            self._create_client_data(client_id, link, 'A')

        # Community B: client_id len(community_a_links) ~ num_clients-1
        offset = len(community_a_links)
        for i, link in enumerate(community_b_links):
            client_id = offset + i
            self._create_client_data(client_id, link, 'B')

        print(f"Total clients: {len(self.client_ids)}")
        for cid in self.client_ids[:3]:
            info = self.client_data[cid]
            print(f"  Client {cid} ({self.client_community[cid]}): "
                  f"train={info['train_frames'].shape[0]}, "
                  f"val={info['val_frames'].shape[0]}, "
                  f"test={info['test_frames'].shape[0]}")
        print(f"  ...")

        # 创建DataLoader
        self._create_data_loaders()

    def _create_client_data(self, client_id: int, link: dict, community: str):
        """为单个客户端创建训练/测试数据"""
        frames = link['features']
        labels = link['labels']

        num_train = int(len(frames) * self.train_ratio)

        self.client_data[client_id] = {
            'train_frames': frames[:num_train],
            'train_labels': labels[:num_train],
            'test_frames': frames[num_train:],
            'test_labels': labels[num_train:],
            'original_center_freq_median': link['center_freq_median'],
        }
        self.client_ids.append(client_id)
        self.client_community[client_id] = community

    def _create_client_data(self, client_id: int, link: dict, community: str):
        """为单个客户端创建 train/val/test 数据（均按时间顺序切分）"""
        frames = link['features']
        labels = link['labels']

        num_train = int(len(frames) * self.train_ratio)
        # 训练集内部再按时间切：最后 val_ratio 作为 validation
        num_fit = int(num_train * (1 - self.val_ratio))

        self.client_data[client_id] = {
            'train_frames': frames[:num_fit],
            'train_labels': labels[:num_fit],
            'val_frames': frames[num_fit:num_train],
            'val_labels': labels[num_fit:num_train],
            'test_frames': frames[num_train:],
            'test_labels': labels[num_train:],
            'original_center_freq_median': link['center_freq_median'],
        }
        self.client_ids.append(client_id)
        self.client_community[client_id] = community

    def _compute_community_stats(self, links: list, name: str):
        """计算某个Community的典型特征统计值（用于迁移模拟）"""
        all_center_freq = []
        all_bandwidth = []
        all_psd = []

        for link in links:
            features = link['features']
            all_center_freq.append(features[:, 2])   # centerFreq
            all_bandwidth.append(features[:, 3])      # bandwidth
            all_psd.append(features[:, 4:20])         # psd x 16

        stats = {
            'center_freq_median': np.median(np.concatenate(all_center_freq)),
            'center_freq_std': np.std(np.concatenate(all_center_freq)),
            'bandwidth_median': np.median(np.concatenate(all_bandwidth)),
            'bandwidth_std': np.std(np.concatenate(all_bandwidth)),
            'psd_median': np.median(np.concatenate(all_psd, axis=0), axis=0),  # (16,)
            'psd_std': np.std(np.concatenate(all_psd, axis=0), axis=0),         # (16,)
        }

        print(f"Community {name} stats: centerFreq_median={stats['center_freq_median']:.2f}, "
              f"bandwidth_median={stats['bandwidth_median']:.2f}")
        return stats

    def _create_data_loaders(self):
        """为每个客户端创建 train/val/test DataLoader"""
        self.train_loaders = {}
        self.val_loaders = {}
        self.test_loaders = {}
        self.train_datasets = {}
        self.val_datasets = {}
        self.test_datasets = {}

        for client_id in self.client_ids:
            data = self.client_data[client_id]

            train_dataset = SC2TimeSeriesDataset(
                data['train_frames'], data['train_labels'], self.time_window
            )
            val_dataset = SC2TimeSeriesDataset(
                data['val_frames'], data['val_labels'], self.time_window
            )
            test_dataset = SC2TimeSeriesDataset(
                data['test_frames'], data['test_labels'], self.time_window
            )

            self.train_datasets[client_id] = train_dataset
            self.val_datasets[client_id] = val_dataset
            self.test_datasets[client_id] = test_dataset

            self.train_loaders[client_id] = DataLoader(
                train_dataset, batch_size=self.batch_size, shuffle=True
            )
            self.val_loaders[client_id] = DataLoader(
                val_dataset, batch_size=self.batch_size, shuffle=False
            )
            self.test_loaders[client_id] = DataLoader(
                test_dataset, batch_size=self.batch_size, shuffle=False
            )

    def get_client_train_loader(self, client_id: int) -> DataLoader:
        """返回指定客户端的训练DataLoader"""
        return self.train_loaders[client_id]

    def get_client_val_loader(self, client_id: int) -> DataLoader:
        """返回指定客户端的验证DataLoader（模型选择 / leader 选举 / best_* 使用）"""
        return self.val_loaders[client_id]

    def get_client_test_loader(self, client_id: int) -> DataLoader:
        """返回指定客户端的测试DataLoader（只在最终评估使用一次）"""
        return self.test_loaders[client_id]

    def get_client_ids(self) -> List[int]:
        """返回所有客户端ID列表"""
        return self.client_ids

    def get_num_clients(self) -> int:
        """返回客户端数量"""
        return len(self.client_ids)

    def get_client_community(self, client_id: int) -> str:
        """返回客户端所属Community"""
        return self.client_community[client_id]

    def get_all_client_communities(self) -> Dict[int, str]:
        """返回所有客户端的Community映射"""
        return self.client_community.copy()

    def update_train_data(self, client_id: int, new_frames: np.ndarray):
        """
        迁移模拟：更新客户端的训练数据

        Args:
            client_id: 客户端ID
            new_frames: 新的特征数据 (num_frames, 20)
        """
        if client_id not in self.client_data:
            raise ValueError(f"Client {client_id} not found")

        # 标签保持不变（rxSuccess不变），只更新特征
        old_data = self.client_data[client_id]
        num_frames = min(len(new_frames), len(old_data['train_labels']))

        old_data['train_frames'] = new_frames[:num_frames]

        # 重新创建DataLoader
        train_dataset = SC2TimeSeriesDataset(
            old_data['train_frames'], old_data['train_labels'][:num_frames], self.time_window
        )
        self.train_datasets[client_id] = train_dataset
        self.train_loaders[client_id] = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )

    def update_test_data(self, client_id: int, new_frames: np.ndarray):
        """
        迁移模拟：更新客户端的测试数据

        Args:
            client_id: 客户端ID
            new_frames: 新的特征数据 (num_frames, 20)
        """
        if client_id not in self.client_data:
            raise ValueError(f"Client {client_id} not found")

        old_data = self.client_data[client_id]
        num_frames = min(len(new_frames), len(old_data['test_labels']))

        old_data['test_frames'] = new_frames[:num_frames]

        test_dataset = SC2TimeSeriesDataset(
            old_data['test_frames'], old_data['test_labels'][:num_frames], self.time_window
        )
        self.test_datasets[client_id] = test_dataset
        self.test_loaders[client_id] = DataLoader(
            test_dataset, batch_size=self.batch_size, shuffle=False
        )

    def update_val_data(self, client_id: int, new_frames: np.ndarray):
        """迁移模拟：更新客户端的验证数据"""
        if client_id not in self.client_data:
            raise ValueError(f"Client {client_id} not found")

        old_data = self.client_data[client_id]
        num_frames = min(len(new_frames), len(old_data['val_labels']))
        old_data['val_frames'] = new_frames[:num_frames]

        val_dataset = SC2TimeSeriesDataset(
            old_data['val_frames'], old_data['val_labels'][:num_frames], self.time_window
        )
        self.val_datasets[client_id] = val_dataset
        self.val_loaders[client_id] = DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False
        )

    @staticmethod
    def _rewrite_features(frames: np.ndarray, stats: dict, legacy_clip: bool = False) -> np.ndarray:
        """把特征中的 centerFreq/bandwidth/psd 替换为目标 Community 的统计分布。

        legacy_clip=True 时沿用旧代码对整行做 [-100, 100] 裁剪（会破坏 centerFreq/
        bandwidth 的量纲，仅用于复现旧数字）；默认只对 PSD 列做合理范围裁剪。
        """
        out = frames.copy()
        out[:, 2] = np.random.normal(
            stats['center_freq_median'], stats['center_freq_std'], out.shape[0]
        )
        out[:, 3] = np.random.normal(
            stats['bandwidth_median'], stats['bandwidth_std'], out.shape[0]
        )
        for j in range(16):
            out[:, 4 + j] = np.random.normal(
                stats['psd_median'][j], stats['psd_std'][j], out.shape[0]
            )
        if legacy_clip:
            return np.clip(out, -100, 100)
        out[:, 4:] = np.clip(out[:, 4:], -120, 0)
        return out

    def simulate_migration(self, client_id: int):
        """
        迁移模拟：将客户端的特征替换为目标Community的典型值

        - A -> B 使用 Community B 的统计量；B -> A 使用 Community A 的统计量
        - 默认改写 train 和 validation，test 保持原始片段
        - legacy_migration=True 时沿用旧行为：两个方向都用 B 统计量，并同时改写 test
        """
        if client_id not in self.client_data:
            raise ValueError(f"Client {client_id} not found")

        old_community = self.client_community[client_id]
        new_community = 'B' if old_community == 'A' else 'A'

        if self.legacy_migration:
            stats = self.community_b_stats
        else:
            stats = self.community_b_stats if new_community == 'B' else self.community_a_stats

        clip_all = self.legacy_migration
        self.update_train_data(
            client_id,
            self._rewrite_features(self.client_data[client_id]['train_frames'], stats, clip_all),
        )
        self.update_val_data(
            client_id,
            self._rewrite_features(self.client_data[client_id]['val_frames'], stats, clip_all),
        )
        if self.legacy_migration:
            self.update_test_data(
                client_id,
                self._rewrite_features(self.client_data[client_id]['test_frames'], stats, clip_all),
            )

        # 更新Community映射
        self.client_community[client_id] = new_community

        print(f"  Client {client_id} migrated: {old_community} -> {new_community}")

    def simulate_migration_to_b(self, client_id: int):
        """
        迁移模拟：将客户端特征替换为Community B的典型值（单向迁移）

        无论客户端原来属于哪个Community，都迁移到Community B的特征空间。
        """
        if client_id not in self.client_data:
            raise ValueError(f"Client {client_id} not found")

        stats = self.community_b_stats

        # 更新训练数据
        train_frames = self.client_data[client_id]['train_frames'].copy()
        train_frames[:, 2] = np.random.normal(
            stats['center_freq_median'], stats['center_freq_std'], train_frames.shape[0]
        )
        train_frames[:, 3] = np.random.normal(
            stats['bandwidth_median'], stats['bandwidth_std'], train_frames.shape[0]
        )
        for j in range(16):
            train_frames[:, 4 + j] = np.random.normal(
                stats['psd_median'][j], stats['psd_std'][j], train_frames.shape[0]
            )
        train_frames = np.clip(train_frames, -100, 100)
        self.update_train_data(client_id, train_frames)

        # 更新测试数据
        test_frames = self.client_data[client_id]['test_frames'].copy()
        test_frames[:, 2] = np.random.normal(
            stats['center_freq_median'], stats['center_freq_std'], test_frames.shape[0]
        )
        test_frames[:, 3] = np.random.normal(
            stats['bandwidth_median'], stats['bandwidth_std'], test_frames.shape[0]
        )
        for j in range(16):
            test_frames[:, 4 + j] = np.random.normal(
                stats['psd_median'][j], stats['psd_std'][j], test_frames.shape[0]
            )
        test_frames = np.clip(test_frames, -100, 100)
        self.update_test_data(client_id, test_frames)

        self.client_community[client_id] = 'B'
        print(f"  Client {client_id} migrated to Community B")

    def get_mixed_test_loader(self) -> DataLoader:
        """返回混合测试集（所有客户端测试数据混合）"""
        all_frames = []
        all_labels = []

        for client_id in self.client_ids:
            data = self.client_data[client_id]
            all_frames.append(data['test_frames'])
            all_labels.append(data['test_labels'])

        mixed_frames = np.concatenate(all_frames, axis=0)
        mixed_labels = np.concatenate(all_labels, axis=0)

        mixed_dataset = SC2TimeSeriesDataset(mixed_frames, mixed_labels, self.time_window)
        return DataLoader(mixed_dataset, batch_size=self.batch_size, shuffle=False)

    def get_community_b_stats(self) -> dict:
        """返回Community B的特征统计值"""
        return self.community_b_stats.copy()

    def clone(self) -> 'SC2FederatedDataLoader':
        """返回一份独立的数据快照（深拷贝），供不同算法/变体从同一初始状态开始。"""
        clone = object.__new__(SC2FederatedDataLoader)
        clone.data_path = self.data_path
        clone.num_clients = self.num_clients
        clone.time_window = self.time_window
        clone.batch_size = self.batch_size
        clone.min_frames = self.min_frames
        clone.train_ratio = self.train_ratio
        clone.val_ratio = self.val_ratio
        clone.legacy_migration = self.legacy_migration
        clone.community_a_stats = copy.deepcopy(self.community_a_stats)
        clone.community_b_stats = copy.deepcopy(self.community_b_stats)
        clone.client_data = copy.deepcopy(self.client_data)
        clone.client_ids = list(self.client_ids)
        clone.client_community = dict(self.client_community)
        clone._create_data_loaders()
        return clone

    def validation_view(self):
        """返回一个训练期视图：get_client_test_loader 指向 validation。

        训练期所有周期性评估、best_* 与 leader 选举都经由该视图完成；
        最终测试时再用原 loader 调用一次，保证 test 只用于最终评估。
        """
        from .validation_view import ValidationLoaderView
        return ValidationLoaderView(self)

