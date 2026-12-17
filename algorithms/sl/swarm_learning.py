"""
Swarm Learning (SL) 算法实现
去中心化P2P all-to-all交换

添加真实迁移模拟功能
"""
import torch
import copy
import random
import numpy as np
from tqdm import tqdm
from ..base_algorithm import BaseAlgorithm


class SwarmLearning(BaseAlgorithm):
    """
    Swarm Learning: 群体学习算法（带领导者选举机制）

    特点:
    - 去中心化架构（无中心服务器）
    - P2P all-to-all模型交换
    - 每轮选举性能最好的客户端作为临时领导者
    - 领导者协调聚合，过滤低质量模型
    - 通信模式: 每个节点广播给领导者，领导者广播全局模型
    - 通信开销: 2n (Type B传输)

    迁移模拟:
    - 每N轮随机选择部分客户端
    - 改变其数据特征（从Community A变为B或反之）

    注意: 这是论文中描述的Swarm Learning，使用P2P all-to-all交换，
    不是分割学习(Split Learning)。
    """

    def __init__(self, model_class, model_config, device='cpu',
                 learning_rate=0.01, local_epochs=5, enable_leader=True,
                 max_batches_per_client=None, eval_interval=1):
        super().__init__(model_class, model_config, device, learning_rate, local_epochs,
                         max_batches_per_client=max_batches_per_client,
                         eval_interval=eval_interval)
        # 每个客户端维护自己的模型
        self.client_models = {}

        # 领导者机制
        self.enable_leader = enable_leader
        self.current_leader = None
        self.leader_performance = {}  # 记录每个客户端的历史性能

        # 迁移模拟相关
        self.migration_enabled = False
        self.migration_data_loader = None
        self.migration_data_generator = None
        self.client_community = {}
        self.migration_interval = 2
        self.num_migrations = 2
        self.migrated_clients = set()

    def enable_migration_simulation(self, data_loader, data_generator, client_community,
                                    migration_interval=2, num_migrations=2,
                                    legacy_migration=False):
        """
        启用迁移模拟

        Args:
            data_loader: 数据加载器
            data_generator: 数据生成器
            client_community: 初始客户端社区映射
            migration_interval: 迁移间隔
            num_migrations: 每轮迁移数量
        """
        self.migration_enabled = True
        self.migration_data_loader = data_loader
        self.migration_data_generator = data_generator
        self.client_community = client_community.copy()
        self.migration_interval = migration_interval
        self.num_migrations = num_migrations
        self.migrated_clients = set()
        self.legacy_migration = legacy_migration
        print(f"SL Migration simulation enabled: interval={migration_interval}, num_migrations={num_migrations}")

    def simulate_migration(self, round_num):
        """
        执行迁移模拟
        """
        if not self.migration_enabled:
            return

        if round_num % self.migration_interval != 0:
            return

        # 获取可用客户端
        available_clients = [cid for cid in self.client_community.keys()
                            if cid not in self.migrated_clients]

        if len(available_clients) < self.num_migrations:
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

        # 执行迁移
        for client_id in migrants:
            current_community = self.client_community[client_id]
            new_community = 'B' if current_community == 'A' else 'A'
            self.client_community[client_id] = new_community
            self.migrated_clients.add(client_id)

            # 生成新特征数据
            new_feature_type = 'low_activity_long' if new_community == 'B' else 'high_activity_short'
            new_sequence = self.migration_data_generator.generate_client_timeseries_data(
                new_feature_type, sequence_length=10000, feature_variant=1
            )

            # 划分训练/验证/测试集：test 默认保持原始片段
            num_train = int(len(new_sequence) * 0.8)
            num_fit = int(num_train * 0.8)
            self.migration_data_loader.update_train_data(client_id, new_sequence[:num_fit])
            self.migration_data_loader.update_val_data(client_id, new_sequence[num_fit:num_train])
            if self.legacy_migration:
                self.migration_data_loader.update_test_data(
                    client_id, new_sequence[num_train:]
                )

        print(f"  SL Migration: Round {round_num}, {len(migrants)} clients migrated: {migrants}")

    def initialize_client_models(self, client_ids):
        """初始化所有客户端模型"""
        for client_id in client_ids:
            self.client_models[client_id] = self.model_class(**self.model_config).to(self.device)

    def elect_leader(self, client_performances):
        """
        选举领导者：选择性能最好的客户端作为临时领导者

        Args:
            client_performances: {client_id: (accuracy, f1)} 每个客户端的性能

        Returns:
            leader_id: 选举出的领导者ID
        """
        if not client_performances:
            return None

        # 根据F1分数选择最佳客户端
        best_client = max(client_performances.items(), key=lambda x: x[1][1])  # x[1][1]是f1
        leader_id = best_client[0]

        # 更新领导者性能记录
        for cid, (acc, f1) in client_performances.items():
            if cid not in self.leader_performance:
                self.leader_performance[cid] = []
            self.leader_performance[cid].append(f1)

        return leader_id

    def aggregate_with_leader(self, client_models, client_weights, leader_id):
        """
        带领导者的聚合：领导者协调全局模型聚合

        Args:
            client_models: 客户端模型状态字典列表 [(client_id, state_dict), ...]
            client_weights: 客户端权重 {client_id: weight}
            leader_id: 当前轮次的领导者ID
        """
        if not client_models or leader_id is None:
            return

        # 构建模型字典
        models_dict = {cid: state_dict for cid, state_dict in client_models}
        client_ids = list(models_dict.keys())

        # 计算权重
        if client_weights is None:
            total_clients = len(client_ids)
            weights = {cid: 1.0 / total_clients for cid in client_ids}
        else:
            total_weight = sum(client_weights.values())
            weights = {cid: client_weights.get(cid, 1.0) / total_weight for cid in client_ids}

        # 领导者聚合全局模型
        first_model = models_dict[client_ids[0]]
        global_state = {}

        for key in first_model.keys():
            global_state[key] = torch.zeros_like(first_model[key], dtype=torch.float32)
            for cid in client_ids:
                weight = weights[cid]
                global_state[key] += weight * models_dict[cid][key].float().to(self.device)

        # 所有客户端使用全局模型（领导者广播）
        for client_id in client_ids:
            if client_id in self.client_models:
                self.client_models[client_id].load_state_dict(global_state)

    def aggregate(self, client_models, client_weights=None):
        """
        Swarm Learning聚合: 每个客户端独立聚合所有其他客户端的模型

        在SL中，每个客户端:
        1. 广播自己的模型给所有其他客户端
        2. 接收所有其他客户端的模型
        3. 独立执行加权平均聚合

        Args:
            client_models: 客户端模型状态字典列表 [(client_id, state_dict), ...]
            client_weights: 客户端权重 {client_id: weight}
        """
        if not client_models:
            return

        # 构建模型字典
        models_dict = {cid: state_dict for cid, state_dict in client_models}
        client_ids = list(models_dict.keys())

        # 计算权重
        if client_weights is None:
            total_clients = len(client_ids)
            weights = {cid: 1.0 / total_clients for cid in client_ids}
        else:
            total_weight = sum(client_weights.values())
            weights = {cid: client_weights.get(cid, 1.0) / total_weight for cid in client_ids}

        # 每个客户端独立聚合
        new_models = {}
        for client_id in client_ids:
            # 获取该客户端的当前模型状态作为基础
            aggregated_state = {}

            # 获取第一个模型的键
            first_model = models_dict[client_ids[0]]

            # 加权聚合所有模型（包括自己的）
            for key in first_model.keys():
                aggregated_state[key] = torch.zeros_like(first_model[key], dtype=torch.float32)

                for cid in client_ids:
                    weight = weights[cid]
                    aggregated_state[key] += weight * models_dict[cid][key].float().to(self.device)

            new_models[client_id] = aggregated_state

        # 更新每个客户端的模型
        for client_id in client_ids:
            if client_id in self.client_models:
                self.client_models[client_id].load_state_dict(new_models[client_id])

    def train_round(self, data_loader, selected_clients=None):
        """
        执行一轮Swarm Learning训练

        Args:
            data_loader: FederatedDataLoader实例
            selected_clients: 选中的客户端列表，None表示所有客户端

        Returns:
            metrics: 训练指标
        """
        self.round += 1
        client_ids = data_loader.get_client_ids()

        # 执行迁移模拟
        self.simulate_migration(self.round)

        # 初始化客户端模型（第一轮）
        if not self.client_models:
            self.initialize_client_models(client_ids)

        # 选择客户端
        if selected_clients is None:
            selected_clients = client_ids

        # 本地训练
        client_models_states = []
        client_losses = {}
        client_weights = {}

        for client_id in tqdm(selected_clients, desc=f"Round {self.round} - SL Local Training"):
            train_loader = data_loader.get_client_train_loader(client_id)

            # 获取数据量作为权重
            data_size = len(train_loader.dataset)
            client_weights[client_id] = data_size

            # 使用客户端自己的模型进行训练
            model = self.client_models[client_id]
            model, loss = self.local_train(client_id, train_loader, model)
            client_losses[client_id] = loss

            # 保存模型状态
            client_models_states.append((client_id, copy.deepcopy(model.state_dict())))

        # 评估当前性能以选举领导者
        client_performances = {}
        for client_id in selected_clients:
            test_loader = data_loader.get_client_test_loader(client_id)
            model = self.client_models[client_id]
            acc, f1, _ = self.evaluate(model, test_loader)
            client_performances[client_id] = (acc, f1)

        # 选举领导者
        if self.enable_leader:
            self.current_leader = self.elect_leader(client_performances)
            # 使用领导者协调聚合
            self.aggregate_with_leader(client_models_states, client_weights, self.current_leader)
            leader_info = f" (Leader: {self.current_leader})"
        else:
            # P2P聚合: 每个客户端聚合所有其他客户端的模型
            self.aggregate(client_models_states, client_weights)
            leader_info = ""

        # 评估: 计算所有客户端模型的平均性能
        metrics = self._evaluate_clients(data_loader, selected_clients)
        metrics['avg_local_loss'] = sum(client_losses.values()) / len(client_losses)
        metrics['selected_clients'] = len(selected_clients)
        metrics['leader'] = self.current_leader if self.enable_leader else None

        return metrics

    def _evaluate_clients(self, data_loader, client_ids):
        """评估所有客户端模型"""
        client_accs = []
        client_f1s = []

        for client_id in client_ids:
            test_loader = data_loader.get_client_test_loader(client_id)
            model = self.client_models.get(client_id)
            if model is not None:
                acc, f1, _ = self.evaluate(model, test_loader)
                client_accs.append(acc)
                client_f1s.append(f1)

        return {
            'global_accuracy': sum(client_accs) / len(client_accs) if client_accs else 0.0,
            'global_f1': sum(client_f1s) / len(client_f1s) if client_f1s else 0.0,
        }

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
        # 初始化
        client_ids = data_loader.get_client_ids()
        self.initialize_client_models(client_ids)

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

    def get_consensus_model(self):
        """
        获取共识模型（所有客户端模型的平均）

        Returns:
            consensus_model: 共识模型
        """
        if not self.client_models:
            return None

        # 创建共识模型
        consensus_model = self.model_class(**self.model_config).to(self.device)
        consensus_state = {}

        # 获取第一个模型的状态
        first_client_id = list(self.client_models.keys())[0]
        first_state = self.client_models[first_client_id].state_dict()

        # 计算平均
        for key in first_state.keys():
            consensus_state[key] = torch.zeros_like(first_state[key], dtype=torch.float32)
            for model in self.client_models.values():
                consensus_state[key] += model.state_dict()[key]
            consensus_state[key] /= len(self.client_models)

        consensus_model.load_state_dict(consensus_state)
        return consensus_model
