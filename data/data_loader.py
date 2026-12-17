"""
联邦学习数据加载器
支持时序预测数据
"""
import copy

from torch.utils.data import DataLoader, Subset
from .synthetic_generator import SpectrumDataset, TimeSeriesDataset


def _client_indices_from_counts(client_sample_counts, target_client_id):
    """根据 TimeSeriesDataset 的 client_sample_counts 构造目标客户端的索引列表。"""
    indices = []
    for cid, count, offset in client_sample_counts:
        if cid == target_client_id:
            indices.extend(range(offset, offset + count))
    return indices


class FederatedDataLoader:
    """联邦学习数据加载器 - 支持时序数据"""

    def __init__(self, train_data, test_data, batch_size=32, time_window=60, use_timeseries=False):
        """
        Args:
            train_data: 训练数据
                - 非时序: {client_id: (data, labels)}
                - 时序: [(client_id, sequence), ...]
            test_data: 测试数据 (同上格式)
            batch_size: 批次大小
            time_window: 时序窗口大小
            use_timeseries: 是否使用时序数据集
        """
        self.train_data = train_data
        self.test_data = test_data
        self.batch_size = batch_size
        self.time_window = time_window
        self.use_timeseries = use_timeseries

        if use_timeseries:
            # 时序数据: [(client_id, sequence), ...]
            self.client_ids = [cid for cid, _ in train_data]
            # 创建时序数据集
            self.train_dataset = TimeSeriesDataset(train_data, time_window)
            self.test_dataset = TimeSeriesDataset(test_data, time_window)
        else:
            # 非时序数据: {client_id: (data, labels)}
            self.client_ids = list(train_data.keys())

    def _get_client_subset_loader(self, dataset, client_id, shuffle):
        """基于 client_sample_counts 为指定 client_id 构造 Subset DataLoader。"""
        indices = _client_indices_from_counts(dataset.client_sample_counts, client_id)
        if not indices:
            # 如果目标客户端没有样本，返回一个空的 DataLoader（空 Subset 也能被安全迭代）
            subset = Subset(dataset, [])
        else:
            subset = Subset(dataset, indices)
        return DataLoader(subset, batch_size=self.batch_size, shuffle=shuffle)

    def get_client_train_loader(self, client_id, shuffle=True):
        """获取客户端训练数据加载器"""
        if self.use_timeseries:
            return self._get_client_subset_loader(self.train_dataset, client_id, shuffle)
        else:
            # 非时序模式：返回特定客户端的数据
            data, labels = self.train_data[client_id]
            dataset = SpectrumDataset(data, labels)
            return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle)

    def get_client_test_loader(self, client_id, shuffle=False):
        """获取客户端测试数据加载器"""
        if self.use_timeseries:
            return self._get_client_subset_loader(self.test_dataset, client_id, shuffle)
        else:
            # 非时序模式：返回特定客户端的数据
            data, labels = self.test_data[client_id]
            dataset = SpectrumDataset(data, labels)
            return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle)

    def get_all_train_data(self):
        """获取所有训练数据（用于全局评估）"""
        if self.use_timeseries:
            return self.train_dataset.samples, self.train_dataset.labels
        else:
            import torch
            all_data = []
            all_labels = []
            for client_id in self.client_ids:
                data, labels = self.train_data[client_id]
                all_data.append(data)
                all_labels.append(labels)
            all_data = torch.FloatTensor(torch.cat([torch.FloatTensor(d) for d in all_data], dim=0))
            all_labels = torch.LongTensor(torch.cat([torch.LongTensor(l) for l in all_labels], dim=0))
            return all_data, all_labels

    def get_all_test_data(self):
        """获取所有测试数据（用于全局评估）"""
        if self.use_timeseries:
            return self.test_dataset.samples, self.test_dataset.labels
        else:
            import torch
            all_data = []
            all_labels = []
            for client_id in self.client_ids:
                data, labels = self.test_data[client_id]
                all_data.append(data)
                all_labels.append(labels)
            all_data = torch.FloatTensor(torch.cat([torch.FloatTensor(d) for d in all_data], dim=0))
            all_labels = torch.LongTensor(torch.cat([torch.LongTensor(l) for l in all_labels], dim=0))
            return all_data, all_labels

    def get_client_ids(self):
        """获取客户端ID列表"""
        return self.client_ids

    def get_num_clients(self):
        """获取客户端数量"""
        return len(self.client_ids)


class TimeSeriesFederatedDataLoader:
    """专门用于时序预测的联邦学习数据加载器（train / validation / test）"""

    def __init__(self, train_sequences, test_sequences, batch_size=32, time_window=60,
                 val_ratio=0.2):
        """
        Args:
            train_sequences: [(client_id, sequence), ...] 训练序列
            test_sequences: [(client_id, sequence), ...] 测试序列
            batch_size: 批次大小
            time_window: 时间窗口大小（过去多少秒预测下一秒）
            val_ratio: 训练序列内部按时间切给 validation 的比例
        """
        raw_train = list(train_sequences)
        self.train_sequences = []
        self.val_sequences = []
        for cid, seq in raw_train:
            cut = int(len(seq) * (1 - val_ratio))
            self.train_sequences.append((cid, seq[:cut]))
            self.val_sequences.append((cid, seq[cut:]))

        self.test_sequences = list(test_sequences)
        self.batch_size = batch_size
        self.time_window = time_window
        self.val_ratio = val_ratio
        self.client_ids = [cid for cid, _ in self.train_sequences]

        # 创建时序数据集
        self.train_dataset = TimeSeriesDataset(self.train_sequences, time_window)
        self.val_dataset = TimeSeriesDataset(self.val_sequences, time_window)
        self.test_dataset = TimeSeriesDataset(self.test_sequences, time_window)

    def get_client_train_loader(self, client_id, shuffle=True):
        """获取客户端训练数据加载器 - 仅返回该客户端数据"""
        indices = _client_indices_from_counts(self.train_dataset.client_sample_counts, client_id)
        subset = Subset(self.train_dataset, indices)
        return DataLoader(subset, batch_size=self.batch_size, shuffle=shuffle)

    def get_client_val_loader(self, client_id, shuffle=False):
        """获取客户端验证数据加载器"""
        indices = _client_indices_from_counts(self.val_dataset.client_sample_counts, client_id)
        subset = Subset(self.val_dataset, indices)
        return DataLoader(subset, batch_size=self.batch_size, shuffle=shuffle)

    def get_client_test_loader(self, client_id, shuffle=False):
        """获取客户端测试数据加载器 - 仅返回该客户端数据"""
        indices = _client_indices_from_counts(self.test_dataset.client_sample_counts, client_id)
        subset = Subset(self.test_dataset, indices)
        return DataLoader(subset, batch_size=self.batch_size, shuffle=shuffle)

    def get_all_train_data(self):
        """获取所有训练数据"""
        return self.train_dataset.samples, self.train_dataset.labels

    def get_all_test_data(self):
        """获取所有测试数据"""
        return self.test_dataset.samples, self.test_dataset.labels

    def get_client_ids(self):
        """获取客户端ID列表"""
        return self.client_ids

    def get_num_clients(self):
        """获取客户端数量"""
        return len(self.client_ids)

    def _replace_sequence(self, sequences, client_id, new_sequence):
        for i, (cid, _) in enumerate(sequences):
            if cid == client_id:
                sequences[i] = (client_id, new_sequence)
                return True
        return False

    def update_train_data(self, client_id, new_sequence):
        """更新客户端的训练数据（用于迁移模拟）"""
        self._replace_sequence(self.train_sequences, client_id, new_sequence)
        self.train_dataset = TimeSeriesDataset(self.train_sequences, self.time_window)

    def update_val_data(self, client_id, new_sequence):
        """更新客户端的验证数据（用于迁移模拟）"""
        self._replace_sequence(self.val_sequences, client_id, new_sequence)
        self.val_dataset = TimeSeriesDataset(self.val_sequences, self.time_window)

    def update_test_data(self, client_id, new_sequence):
        """更新客户端的测试数据（用于迁移模拟，legacy 行为）"""
        self._replace_sequence(self.test_sequences, client_id, new_sequence)
        self.test_dataset = TimeSeriesDataset(self.test_sequences, self.time_window)

    def clone(self) -> 'TimeSeriesFederatedDataLoader':
        """返回一份独立的数据快照。"""
        clone = object.__new__(TimeSeriesFederatedDataLoader)
        clone.train_sequences = copy.deepcopy(self.train_sequences)
        clone.val_sequences = copy.deepcopy(self.val_sequences)
        clone.test_sequences = copy.deepcopy(self.test_sequences)
        clone.batch_size = self.batch_size
        clone.time_window = self.time_window
        clone.val_ratio = self.val_ratio
        clone.client_ids = list(self.client_ids)
        clone.train_dataset = TimeSeriesDataset(clone.train_sequences, clone.time_window)
        clone.val_dataset = TimeSeriesDataset(clone.val_sequences, clone.time_window)
        clone.test_dataset = TimeSeriesDataset(clone.test_sequences, clone.time_window)
        return clone

    def validation_view(self):
        """训练期视图：get_client_test_loader -> validation。"""
        from .validation_view import ValidationLoaderView
        return ValidationLoaderView(self)
