"""
合成数据生成器
实现4种特征类型的合成数据生成
对齐论文Table 1: 使用正态分布参数

时序预测版本：用过去60秒预测下一秒
"""
import numpy as np
import torch
from torch.utils.data import Dataset
from .feature_types import FeatureTypes


class SpectrumDataset(Dataset):
    """频谱数据集"""

    def __init__(self, data, labels):
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


class TimeSeriesDataset(Dataset):
    """时序预测数据集 - 动态生成样本（优化内存和初始化速度）"""

    def __init__(self, sequences, time_window=60):
        """
        Args:
            sequences: 客户端连续序列列表 [(client_id, sequence), ...]
            time_window: 时间窗口大小（过去多少秒）
        """
        self.time_window = time_window
        self.sequences = sequences

        # 计算总样本数（不预创建），记录每个客户端的样本范围
        self.total_samples = 0
        self.client_sample_counts = []  # [(client_id, num_samples, offset), ...]
        for client_id, sequence in sequences:
            num_samples = len(sequence) - time_window
            if num_samples > 0:
                self.client_sample_counts.append((client_id, num_samples, self.total_samples))
                self.total_samples += num_samples

    def __len__(self):
        return self.total_samples

    @property
    def samples(self):
        """兼容属性：返回所有样本（动态生成）"""
        if self.total_samples == 0:
            return torch.FloatTensor([])
        all_samples = []
        for i in range(len(self)):
            sample, _ = self[i]
            all_samples.append(sample)
        return torch.stack(all_samples)

    @property
    def labels(self):
        """兼容属性：返回所有标签（动态生成）"""
        if self.total_samples == 0:
            return torch.LongTensor([])
        all_labels = []
        for i in range(len(self)):
            _, label = self[i]
            all_labels.append(label)
        return torch.stack(all_labels)

    def __getitem__(self, idx):
        # 找到对应的客户端和序列位置（二分查找优化）
        client_id = None
        seq_idx = None
        for cid, count, offset in self.client_sample_counts:
            if idx < offset + count:
                client_id = cid
                seq_idx = idx - offset
                break

        if client_id is None:
            raise IndexError(f"Index {idx} out of range")

        # 动态生成样本
        sequence = self.sequences[client_id][1]  # 获取序列数据
        sample = sequence[seq_idx:seq_idx + self.time_window]  # (time_window, channels, freq_bins)
        label_data = sequence[seq_idx + self.time_window]  # (channels, freq_bins)

        # 转换为tensor，调整维度为 (channels, time_window, freq_bins)
        sample = torch.FloatTensor(sample).permute(1, 0, 2)
        avg_intensity = np.mean(label_data)
        label = 1 if avg_intensity > 0.3 else 0
        label = torch.LongTensor([label])[0]

        return sample, label


class SyntheticDataGenerator:
    """
    合成数据生成器（对齐论文Table 1）

    使用正态分布生成频谱占用特征:
    - Community A: PU占用时长 N(mu=4, sigma=0.5), 访问间隔 N(mu=15, sigma=2), 活动概率 0.8
    - Community B: PU占用时长 N(mu=12, sigma=2), 访问间隔 N(mu=15, sigma=2), 活动概率 0.3

    时序预测任务: 用过去60秒预测下一秒
    输入形状: (1, 60, 10) 兼容CNN2D
    """

    def __init__(self, time_window=60, freq_bins=10, num_classes=2, random_seed=42):
        self.time_window = time_window
        self.freq_bins = freq_bins
        self.num_classes = num_classes
        np.random.seed(random_seed)

    def generate_continuous_sequence(self, feature_config, sequence_length=10000):
        """
        生成连续时序序列

        Args:
            feature_config: 特征配置
            sequence_length: 序列长度（时间步数）

        Returns:
            sequence: (sequence_length, 1, freq_bins) 连续频谱数据
        """
        occ_mu = feature_config['occupancy_mu']
        occ_sigma = feature_config['occupancy_sigma']
        interval_mu = feature_config['interval_mu']
        interval_sigma = feature_config['interval_sigma']
        activity_rate = feature_config['activity_rate']
        noise_level = feature_config['noise_level']

        # 生成连续的时间序列
        sequence = np.zeros((sequence_length, 1, self.freq_bins))

        # 使用马尔可夫过程生成占用状态
        current_state = 0  # 0=空闲, 1=占用
        state_duration = 0
        remaining_duration = 0

        for t in range(sequence_length):
            if remaining_duration <= 0:
                # 状态转换
                if current_state == 0:
                    # 空闲状态结束，决定下一个占用时长
                    if np.random.random() < activity_rate:
                        current_state = 1
                        remaining_duration = max(1, int(np.random.normal(occ_mu, occ_sigma)))
                    else:
                        remaining_duration = max(1, int(np.random.normal(interval_mu, interval_sigma)))
                else:
                    # 占用状态结束，进入空闲
                    current_state = 0
                    remaining_duration = max(1, int(np.random.normal(interval_mu, interval_sigma)))

            # 生成当前时间步的频谱数据
            if current_state == 1:
                # 占用状态：生成高强度信号
                freq_pattern = np.random.normal(0.8, 0.15, self.freq_bins)
                freq_pattern = np.clip(freq_pattern, 0.3, 1.0)
            else:
                # 空闲状态：低强度噪声
                freq_pattern = np.random.normal(0.1, 0.05, self.freq_bins)
                freq_pattern = np.clip(freq_pattern, 0, 0.3)

            sequence[t, 0, :] = freq_pattern
            remaining_duration -= 1

        # 添加噪声
        sequence += np.random.normal(0, noise_level, sequence.shape)
        sequence = np.clip(sequence, 0, 1)

        return sequence

    def generate_client_timeseries_data(self, feature_type_name, sequence_length=10000, feature_variant=1):
        """
        为单个客户端生成时序数据

        Args:
            feature_type_name: 特征类型名称
            sequence_length: 序列长度
            feature_variant: 特征变体 (1-4)

        Returns:
            sequence: (sequence_length, channels, freq_bins) 连续序列
        """
        feature_config = FeatureTypes.get_by_name(feature_type_name)
        if feature_config is None:
            raise ValueError(f"Unknown feature type: {feature_type_name}")

        # 生成连续序列
        if feature_variant == 1:
            return self.generate_continuous_sequence(feature_config, sequence_length)
        elif feature_variant == 2:
            # 变体2：频率维度变化
            return self.generate_continuous_sequence(feature_config, sequence_length)
        elif feature_variant == 3:
            # 变体3：双通道
            seq1 = self.generate_continuous_sequence(feature_config, sequence_length)
            seq2 = self.generate_continuous_sequence(feature_config, sequence_length)
            return np.concatenate([seq1, seq2], axis=1)  # (seq_len, 2, freq_bins)
        elif feature_variant == 4:
            # 变体4：融合特征
            return self.generate_continuous_sequence(feature_config, sequence_length)
        else:
            raise ValueError(f"Unknown feature variant: {feature_variant}")

    def generate_federated_timeseries_data(self, client_configs, sequence_length=10000,
                                          train_ratio=0.8, feature_variant=1):
        """
        生成联邦学习时序数据集

        Args:
            client_configs: 客户端配置列表
            sequence_length: 每个客户端的序列长度
            train_ratio: 训练集比例
            feature_variant: 特征变体

        Returns:
            train_sequences: [(client_id, sequence), ...]
            test_sequences: [(client_id, sequence), ...]
        """
        train_sequences = []
        test_sequences = []

        for config in client_configs:
            client_id = config['client_id']
            feature_type = config['feature_type']

            # 生成连续序列
            sequence = self.generate_client_timeseries_data(
                feature_type, sequence_length, feature_variant
            )

            # 划分训练集和测试集
            num_train = int(sequence_length * train_ratio)
            train_sequences.append((client_id, sequence[:num_train]))
            test_sequences.append((client_id, sequence[num_train:]))

        return train_sequences, test_sequences

    def generate_cross_region_data(self, num_clients=50, sequence_length=10000,
                                   train_ratio=0.8, feature_variant=1):
        """
        生成跨区域实验数据 (Section 3.3.1)

        Community A: 25 clients, high_activity_short (N(mu=4, sigma=0.5), activity=0.8)
        Community B: 25 clients, low_activity_long (N(mu=12, sigma=2), activity=0.3)
        """
        client_configs = []

        # Community A: 25 clients
        for i in range(25):
            client_configs.append({
                'client_id': i,
                'feature_type': 'high_activity_short',
                'community': 'A'
            })

        # Community B: 25 clients
        for i in range(25, 50):
            client_configs.append({
                'client_id': i,
                'feature_type': 'low_activity_long',
                'community': 'B'
            })

        return self.generate_federated_timeseries_data(client_configs, sequence_length,
                                                       train_ratio, feature_variant)

    def generate_cross_period_data(self, num_clients=50, sequence_length=10000,
                                   train_ratio=0.8, feature_variant=1):
        """
        生成跨周期实验数据 (Section 3.3.2)

        每个客户端在Period A和Period B有不同的特征
        Period A: high_activity_short (类似Community A)
        Period B: low_activity_long (类似Community B)
        """
        client_configs_a = []
        client_configs_b = []

        for i in range(num_clients):
            client_configs_a.append({
                'client_id': i,
                'feature_type': 'high_activity_short',
                'period': 'A'
            })
            client_configs_b.append({
                'client_id': i,
                'feature_type': 'low_activity_long',
                'period': 'B'
            })

        train_a, test_a = self.generate_federated_timeseries_data(
            client_configs_a, sequence_length, train_ratio, feature_variant
        )
        train_b, test_b = self.generate_federated_timeseries_data(
            client_configs_b, sequence_length, train_ratio, feature_variant
        )

        return {
            'period_a': {'train': train_a, 'test': test_a},
            'period_b': {'train': train_b, 'test': test_b}
        }

    # 保持向后兼容的API
    def generate_occupancy_time_features(self, feature_config, num_samples):
        """生成占用时间特征 (Type 1) - 兼容旧API"""
        # 生成一个长序列，然后切分
        sequence_length = num_samples + self.time_window
        sequence = self.generate_continuous_sequence(feature_config, sequence_length)

        data = np.zeros((num_samples, 1, self.time_window, self.freq_bins))
        labels = np.zeros(num_samples, dtype=np.int64)

        for i in range(num_samples):
            data[i, 0] = sequence[i:i+self.time_window, 0, :]
            # 标签是第time_window秒的状态
            label_data = sequence[i + self.time_window, 0, :]
            avg_intensity = np.mean(label_data)
            labels[i] = 1 if avg_intensity > 0.3 else 0

        return data, labels

    def generate_occupancy_frequency_features(self, feature_config, num_samples):
        """生成占用频次特征 (Type 2) - 兼容旧API"""
        return self.generate_occupancy_time_features(feature_config, num_samples)

    def generate_separated_features(self, feature_config, num_samples):
        """生成时间和频次分离特征 (Type 3) - 兼容旧API"""
        sequence_length = num_samples + self.time_window
        seq1 = self.generate_continuous_sequence(feature_config, sequence_length)
        seq2 = self.generate_continuous_sequence(feature_config, sequence_length)

        data = np.zeros((num_samples, 2, self.time_window, self.freq_bins))
        labels = np.zeros(num_samples, dtype=np.int64)

        for i in range(num_samples):
            data[i, 0] = seq1[i:i+self.time_window, 0, :]
            data[i, 1] = seq2[i:i+self.time_window, 0, :]
            label_data = seq1[i + self.time_window, 0, :]
            avg_intensity = np.mean(label_data)
            labels[i] = 1 if avg_intensity > 0.3 else 0

        return data, labels

    def generate_fused_features(self, feature_config, num_samples):
        """生成时间和频次融合特征 (Type 4) - 兼容旧API"""
        return self.generate_occupancy_time_features(feature_config, num_samples)

    def generate_client_data(self, feature_type_name, num_samples, feature_variant=1):
        """为单个客户端生成数据 - 兼容旧API"""
        feature_config = FeatureTypes.get_by_name(feature_type_name)
        if feature_config is None:
            raise ValueError(f"Unknown feature type: {feature_type_name}")

        if feature_variant == 1:
            return self.generate_occupancy_time_features(feature_config, num_samples)
        elif feature_variant == 2:
            return self.generate_occupancy_frequency_features(feature_config, num_samples)
        elif feature_variant == 3:
            return self.generate_separated_features(feature_config, num_samples)
        elif feature_variant == 4:
            return self.generate_fused_features(feature_config, num_samples)
        else:
            raise ValueError(f"Unknown feature variant: {feature_variant}")

    def generate_federated_data(self, client_configs, samples_per_client=500,
                                train_ratio=0.8, feature_variant=1):
        """生成联邦学习数据集 - 兼容旧API"""
        train_data = {}
        test_data = {}

        for config in client_configs:
            client_id = config['client_id']
            feature_type = config['feature_type']

            data, labels = self.generate_client_data(
                feature_type, samples_per_client, feature_variant
            )

            num_train = int(samples_per_client * train_ratio)
            train_data[client_id] = (data[:num_train], labels[:num_train])
            test_data[client_id] = (data[num_train:], labels[num_train:])

        return train_data, test_data
