"""
FedAvg算法实现
标准联邦学习，中心化聚合

添加真实迁移模拟功能
"""
import torch
import copy
import random
import numpy as np
from tqdm import tqdm
from ..base_algorithm import BaseAlgorithm


class FedAvg(BaseAlgorithm):
    """
    FedAvg: 标准联邦学习算法

    特点:
    - 中心化架构（服务器-客户端）
    - 服务器执行聚合
    - 通信模式: 上传→聚合→广播
    - 通信开销: 2n (Type B传输)

    迁移模拟:
    - 每N轮随机选择部分客户端
    - 改变其数据特征（从Community A变为B或反之）
    """

    def __init__(self, model_class, model_config, device='cpu',
                 learning_rate=0.01, local_epochs=5, client_fraction=1.0,
                 max_batches_per_client=None, eval_interval=1):
        """
        Args:
            client_fraction: 每轮选择的客户端比例
        """
        super().__init__(model_class, model_config, device, learning_rate, local_epochs,
                         max_batches_per_client=max_batches_per_client,
                         eval_interval=eval_interval)
        self.client_fraction = client_fraction
        self.client_data_sizes = {}

        # 迁移模拟相关
        self.migration_enabled = False
        self.migration_data_loader = None
        self.migration_data_generator = None
        self.client_community = {}  # 客户端当前所属社区
        self.migration_interval = 2
        self.num_migrations = 2
        self.migrated_clients = set()  # 已迁移的客户端

    def enable_migration_simulation(self, data_loader, data_generator, client_community,
                                    migration_interval=2, num_migrations=2,
                                    legacy_migration=False):
        """
        启用迁移模拟

        Args:
            data_loader: 数据加载器（用于更新数据）
            data_generator: 数据生成器（用于生成新特征数据）
            client_community: 初始客户端社区映射 {client_id: 'A'/'B'}
            migration_interval: 迁移间隔（轮数）
            num_migrations: 每轮迁移的客户端数量
        """
        self.migration_enabled = True
        self.migration_data_loader = data_loader
        self.migration_data_generator = data_generator
        self.client_community = client_community.copy()
        self.migration_interval = migration_interval
        self.num_migrations = num_migrations
        self.migrated_clients = set()
        self.legacy_migration = legacy_migration
        print(f"Migration simulation enabled: interval={migration_interval}, num_migrations={num_migrations}")

    def simulate_migration(self, round_num):
        """
        执行迁移模拟

        每N轮随机选择部分客户端，改变其数据特征
        """
        if not self.migration_enabled:
            return

        if round_num % self.migration_interval != 0:
            return

        # 获取可用的客户端（未迁移或可以再次迁移的）
        available_clients = [cid for cid in self.client_community.keys()
                            if cid not in self.migrated_clients]

        if len(available_clients) < self.num_migrations:
            # 如果可用客户端不足，重置一些已迁移的客户端
            reset_count = self.num_migrations - len(available_clients)
            reset_clients = list(self.migrated_clients)[:reset_count]
            for cid in reset_clients:
                self.migrated_clients.discard(cid)
            available_clients.extend(reset_clients)

        # 每方向选择 num_migrations 个客户端（A->B 与 B->A 各一组）
        migrants = []
        for comm in ('A', 'B'):
            candidates = [cid for cid in available_clients
                          if self.client_community.get(cid) == comm]
            if len(candidates) < self.num_migrations:
                reset = [cid for cid in self.migrated_clients
                         if self.client_community.get(cid) == comm][:self.num_migrations]
                for cid in reset:
                    self.migrated_clients.discard(cid)
                    if cid not in candidates:
                        candidates.append(cid)
            if candidates:
                migrants.extend(random.sample(candidates, min(self.num_migrations, len(candidates))))

        # 执行迁移：改变客户端数据特征
        for client_id in migrants:
            current_community = self.client_community[client_id]
            # 切换到另一个社区
            new_community = 'B' if current_community == 'A' else 'A'
            self.client_community[client_id] = new_community
            self.migrated_clients.add(client_id)

            # 生成新特征的数据
            new_feature_type = 'low_activity_long' if new_community == 'B' else 'high_activity_short'
            new_sequence = self.migration_data_generator.generate_client_timeseries_data(
                new_feature_type, sequence_length=10000, feature_variant=1
            )

            # 划分训练集/验证集/测试集：test 默认保持原始片段
            num_train = int(len(new_sequence) * 0.8)
            num_fit = int(num_train * 0.8)
            self.migration_data_loader.update_train_data(client_id, new_sequence[:num_fit])
            self.migration_data_loader.update_val_data(client_id, new_sequence[num_fit:num_train])
            if self.legacy_migration:
                self.migration_data_loader.update_test_data(
                    client_id, new_sequence[num_train:]
                )

        print(f"  Migration: Round {round_num}, {len(migrants)} clients migrated: {migrants}")

    def aggregate(self, client_models, client_weights=None):
        """
        FedAvg聚合: 加权平均

        Args:
            client_models: 客户端模型状态字典列表 [(client_id, state_dict), ...]
            client_weights: 客户端权重 {client_id: weight}
        """
        if not client_models:
            return

        # 获取全局模型状态
        global_state = self.global_model.state_dict()

        # 计算权重
        if client_weights is None:
            # 均匀权重
            total_clients = len(client_models)
            weights = {client_id: 1.0 / total_clients for client_id, _ in client_models}
        else:
            total_weight = sum(client_weights.values())
            weights = {cid: w / total_weight for cid, w in client_weights.items()}

        # 加权聚合
        aggregated_state = {}
        for key in global_state.keys():
            aggregated_state[key] = torch.zeros_like(global_state[key], dtype=torch.float32)

        for client_id, state_dict in client_models:
            weight = weights.get(client_id, 1.0 / len(client_models))
            for key in global_state.keys():
                aggregated_state[key] += weight * state_dict[key].float().to(self.device)

        # 更新全局模型
        self.global_model.load_state_dict(aggregated_state)

    def train_round(self, data_loader, selected_clients=None):
        """
        执行一轮FedAvg训练

        Args:
            data_loader: FederatedDataLoader实例
            selected_clients: 选中的客户端列表，None表示按比例随机选择

        Returns:
            metrics: 训练指标
        """
        self.round += 1
        client_ids = data_loader.get_client_ids()

        # 执行迁移模拟
        self.simulate_migration(self.round)

        # 选择客户端
        if selected_clients is None:
            num_select = max(1, int(len(client_ids) * self.client_fraction))
            selected_clients = list(torch.randperm(len(client_ids))[:num_select].numpy())
            selected_clients = [client_ids[i] for i in selected_clients]

        # 本地训练
        client_models = []
        client_losses = {}
        client_weights = {}

        for client_id in tqdm(selected_clients, desc=f"Round {self.round} - Local Training"):
            train_loader = data_loader.get_client_train_loader(client_id)

            # 获取数据量作为权重
            data_size = len(train_loader.dataset)
            client_weights[client_id] = data_size

            # 本地训练
            model, loss = self.local_train(client_id, train_loader)
            client_losses[client_id] = loss

            # 保存模型状态
            client_models.append((client_id, copy.deepcopy(model.state_dict())))

        # 服务器聚合
        self.aggregate(client_models, client_weights)

        # 评估
        metrics = self._evaluate_global(data_loader)
        metrics['avg_local_loss'] = sum(client_losses.values()) / len(client_losses)
        metrics['selected_clients'] = len(selected_clients)

        return metrics

    def _evaluate_global(self, data_loader):
        """评估全局模型"""
        client_accs = []
        client_f1s = []

        for client_id in data_loader.get_client_ids():
            test_loader = data_loader.get_client_test_loader(client_id)
            acc, f1, _ = self.evaluate(self.global_model, test_loader)
            client_accs.append(acc)
            client_f1s.append(f1)

        return {
            'global_accuracy': sum(client_accs) / len(client_accs),
            'global_f1': sum(client_f1s) / len(client_f1s),
        }

    def evaluate_final(self, data_loader, client_ids=None):
        """最终测试评估（test 只在这里使用一次）"""
        return self._evaluate_global(data_loader)

    def train(self, data_loader, num_rounds, eval_interval=1):
        """
        完整训练流程

        Args:
            data_loader: FederatedDataLoader实例
            num_rounds: 训练轮数
            eval_interval: 评估间隔

        Returns:
            history: 训练历史
        """
        self.initialize_global_model()

        history = {
            'rounds': [],
            'accuracy': [],
            'f1': [],
            'loss': [],
        }

        for round_idx in range(1, num_rounds + 1):
            metrics = self.train_round(data_loader)

            if round_idx % eval_interval == 0 or round_idx == num_rounds:
                history['rounds'].append(round_idx)
                history['accuracy'].append(metrics['global_accuracy'])
                history['f1'].append(metrics['global_f1'])
                history['loss'].append(metrics['avg_local_loss'])

                print(f"Round {round_idx}: Acc={metrics['global_accuracy']:.4f}, "
                      f"F1={metrics['global_f1']:.4f}, Loss={metrics['avg_local_loss']:.4f}")

            if self.check_convergence(metrics['global_f1'], round_idx):
                print(f"Converged at round {round_idx} (F1={metrics['global_f1']:.4f})")
                break

        return history
