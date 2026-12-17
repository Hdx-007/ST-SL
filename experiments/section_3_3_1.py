"""
Section 3.3.1 跨区域泛化实验
50节点跨区域泛化能力验证

时序预测版本：用过去60秒预测下一秒
支持合成数据和DARPA SC2真实数据集
"""
import os
import sys
import torch
import numpy as np
import random
from typing import Dict

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.experiment_config import ExperimentConfig
from data.synthetic_generator import SyntheticDataGenerator, TimeSeriesDataset
from data.data_loader import TimeSeriesFederatedDataLoader
from data.feature_types import FeatureTypes
from models.cnn2d import CNN2D, CNN2DSmall
from algorithms.fl.fedavg import FedAvg
from algorithms.sl.swarm_learning import SwarmLearning
from algorithms.hfl.hierarchical_fl import HierarchicalFL
from algorithms.stsl.stsl_algorithm import STSLAlgorithm
from evaluation.metrics import MetricsCalculator
from evaluation.analyzer import ExperimentAnalyzer


class CrossRegionExperiment:
    """
    Section 3.3.1 跨区域泛化实验

    实验设置:
    - 客户端数: 50
    - Community A: 25 clients
    - Community B: 25 clients
    - 设备迁移: 每2轮有2个SU迁移
    - 时序预测: 用过去60秒预测下一秒

    数据模式:
    - synthetic: 使用合成数据生成器 (原始版本)
    - sc2: 使用DARPA SC2真实数据集

    对比算法:
    1. CNN2D (独立训练基线)
    2. FL (FedAvg)
    3. SL (Swarm Learning)
    4. HFL (Hierarchical FL)
    5. ST-SL (本文方法)
    """

    def __init__(self, num_clients=50, num_rounds=100, local_epochs=1,
                 learning_rate=0.01, batch_size=32, device='cpu',
                 results_dir='results', time_window=60,
                 data_mode='synthetic', sc2_data_path=None):
        """
        Args:
            data_mode: 'synthetic' 或 'sc2'
            sc2_data_path: SC2数据集pickle文件路径（data_mode='sc2'时必需）
        """
        self.num_clients = num_clients
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.device = device
        self.results_dir = results_dir
        self.time_window = time_window
        self.data_mode = data_mode
        self.sc2_data_path = sc2_data_path

        # 迁移参数（可由外部设置）
        self.migration_interval = 2
        self.num_migrations = 2

        # 根据数据模式设置模型配置
        if data_mode == 'sc2':
            # SC2数据: 20维特征 (snr, mcs, centerFreq, bandwidth, psd x 16)
            self.input_width = 20
            self.model_class = CNN2DSmall
            self.model_config = {
                'input_channels': 1,
                'num_classes': 2,
                'input_height': time_window,
                'input_width': self.input_width,
                'dropout': 0.3
            }
        else:
            # 合成数据: 10维特征
            self.input_width = 10
            self.data_generator = SyntheticDataGenerator(
                time_window=time_window, freq_bins=10, random_seed=42
            )
            self.model_config = {
                'input_channels': 1,
                'num_classes': 2,
                'input_height': time_window,
                'input_width': self.input_width,
                'dropout': 0.3
            }
            self.model_class = CNN2DSmall

        # 实验结果
        self.histories: Dict[str, Dict] = {}
        self.results: Dict[str, Dict] = {}

        # 分析器
        self.analyzer = ExperimentAnalyzer(results_dir)

        # 客户端社区映射（用于迁移模拟，在prepare_data中设置）
        self.client_community = {}

    def prepare_data(self):
        """准备实验数据"""
        if self.data_mode == 'sc2':
            self._prepare_sc2_data()
        else:
            self._prepare_synthetic_data()

    def _prepare_sc2_data(self):
        """准备SC2真实数据"""
        from data.sc2_data_loader import SC2FederatedDataLoader

        print("Preparing SC2 real data...")

        self.data_loader = SC2FederatedDataLoader(
            data_path=self.sc2_data_path,
            num_clients=self.num_clients,
            time_window=self.time_window,
            batch_size=self.batch_size,
            min_frames=10000,
            train_ratio=0.8,
        )

        # 从数据加载器获取Community映射
        self.client_community = self.data_loader.get_all_client_communities()

        # 统计Community分布
        comm_a = sum(1 for v in self.client_community.values() if v == 'A')
        comm_b = sum(1 for v in self.client_community.values() if v == 'B')
        print(f"SC2 data prepared: {self.num_clients} clients "
              f"(A: {comm_a}, B: {comm_b}), time_window={self.time_window}, "
              f"input_width={self.input_width}")

    def _prepare_synthetic_data(self):
        """准备合成数据（原始版本）"""
        print("Preparing cross-region time-series data...")

        train_sequences, test_sequences = self.data_generator.generate_cross_region_data(
            num_clients=self.num_clients,
            sequence_length=500,
            train_ratio=0.8,
            feature_variant=1
        )

        self.data_loader = TimeSeriesFederatedDataLoader(
            train_sequences, test_sequences,
            batch_size=self.batch_size,
            time_window=self.time_window
        )

        self.train_sequences = train_sequences
        self.test_sequences = test_sequences

        # 合成数据的Community映射
        self.client_community = {}
        for i in range(25):
            self.client_community[i] = 'A'
        for i in range(25, 50):
            self.client_community[i] = 'B'

        print(f"Synthetic data prepared: {self.num_clients} clients, "
              f"time_window={self.time_window}")

    def _sc2_migrate_client(self, client_id):
        """SC2模式下的迁移模拟：交换特征"""
        self.data_loader.simulate_migration(client_id)

    def _synthetic_migrate_client(self, client_id):
        """合成数据模式下的迁移模拟"""
        current_community = self.client_community.get(client_id, 'A')
        new_community = 'B' if current_community == 'A' else 'A'
        self.client_community[client_id] = new_community

        new_feature_type = 'low_activity_long' if new_community == 'B' else 'high_activity_short'
        new_sequence = self.data_generator.generate_client_timeseries_data(
            new_feature_type, sequence_length=10000, feature_variant=1
        )

        num_train = int(len(new_sequence) * 0.8)
        self.data_loader.update_train_data(client_id, new_sequence[:num_train])
        self.data_loader.update_test_data(client_id, new_sequence[num_train:])

    def run_cnn2d_baseline(self):
        """运行CNN2D独立训练基线"""
        print("\n" + "="*60)
        print("Running CNN2D Baseline (Independent Training)")
        print("="*60)

        import torch.nn as nn
        import torch.optim as optim

        client_accs = []
        client_f1s = []

        client_ids = self.data_loader.get_client_ids()

        for client_id in client_ids:
            # 创建模型
            model = self.model_class(**self.model_config).to(self.device)

            # 创建算法实例用于评估
            algo = FedAvg(self.model_class, self.model_config, self.device,
                         self.learning_rate, self.local_epochs)
            algo.global_model = model

            # 获取该客户端自己的训练数据
            train_loader = self.data_loader.get_client_train_loader(client_id)

            # 优化器
            optimizer = optim.SGD(model.parameters(), lr=self.learning_rate, momentum=0.9)
            criterion = nn.CrossEntropyLoss()

            # 本地训练
            model.train()
            for epoch in range(self.local_epochs):
                for data, target in train_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    optimizer.zero_grad()
                    output = model(data)
                    loss = criterion(output, target)
                    loss.backward()
                    optimizer.step()

            # 模拟迁移后评估
            if self.data_mode == 'sc2':
                # SC2: 使用特征交换模拟迁移
                test_loader = self.data_loader.get_client_test_loader(client_id)
                # 先在原始测试集上评估
                acc_before, f1_before, _ = algo.evaluate(model, test_loader)

                # 模拟迁移：替换测试数据的特征
                self._sc2_migrate_client(client_id)
                migrated_test_loader = self.data_loader.get_client_test_loader(client_id)
                acc, f1, _ = algo.evaluate(model, migrated_test_loader)
            else:
                # 合成数据: 生成新分布的测试数据
                if client_id < 25:
                    new_feature_config = FeatureTypes.LOW_ACTIVITY_LONG
                else:
                    new_feature_config = FeatureTypes.HIGH_ACTIVITY_SHORT

                new_sequence = self.data_generator.generate_continuous_sequence(
                    new_feature_config, sequence_length=500
                )
                test_start = int(len(new_sequence) * 0.8)
                test_sequence = new_sequence[test_start:]
                from data.synthetic_generator import TimeSeriesDataset
                from torch.utils.data import DataLoader
                test_dataset = TimeSeriesDataset([(0, test_sequence)], time_window=60)
                migrated_test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
                acc, f1, _ = algo.evaluate(model, migrated_test_loader)

            client_accs.append(acc)
            client_f1s.append(f1)

            if (client_id + 1) % 10 == 0:
                print(f"  CNN2D: {client_id + 1}/{len(client_ids)} clients done")

        avg_acc = sum(client_accs) / len(client_accs)
        avg_f1 = sum(client_f1s) / len(client_f1s)

        history = {
            'rounds': list(range(1, self.num_rounds + 1)),
            'accuracy': [avg_acc] * self.num_rounds,
            'f1': [avg_f1] * self.num_rounds,
            'loss': [0.5] * self.num_rounds,
        }

        self.histories['CNN2D'] = history

        result = {
            'final_accuracy': avg_acc,
            'final_f1': avg_f1,
            'best_accuracy': avg_acc,
            'best_f1': avg_f1,
            'convergence_round': self.num_rounds,
            'comm_cost_gb': 0,
        }

        self.results['CNN2D'] = result
        print(f"CNN2D - Final Acc: {avg_acc:.4f}, F1: {avg_f1:.4f}")

        return history, result

    def run_fedavg(self):
        """运行FedAvg (FL) - 带迁移模拟"""
        print("\n" + "="*60)
        print("Running FedAvg (FL) with Migration Simulation")
        print("="*60)

        algo = FedAvg(self.model_class, self.model_config, self.device,
                     self.learning_rate, self.local_epochs)

        if self.data_mode == 'sc2':
            # SC2模式：使用自定义迁移逻辑
            history = self._run_algorithm_with_sc2_migration(algo, 'FL')
        else:
            # 合成数据模式：使用原始迁移逻辑
            algo.enable_migration_simulation(
                data_loader=self.data_loader,
                data_generator=self.data_generator,
                client_community=self.client_community,
                migration_interval=self.migration_interval,
                num_migrations=self.num_migrations
            )
            history = algo.train(self.data_loader, self.num_rounds, eval_interval=10)

        self.histories['FL'] = history

        result = {
            'final_accuracy': history['accuracy'][-1],
            'final_f1': history['f1'][-1],
            'best_accuracy': max(history['accuracy']),
            'best_f1': max(history['f1']),
            'convergence_round': MetricsCalculator.calculate_convergence_round(history),
            'comm_cost_gb': MetricsCalculator.calculate_communication_cost(
                'fl', self.num_clients, self.num_rounds, 1.0) / 1024,
        }

        self.results['FL'] = result
        print(f"FL - Final Acc: {result['final_accuracy']:.4f}, F1: {result['final_f1']:.4f}")

        return history, result

    def run_swarm_learning(self):
        """运行Swarm Learning (SL) - 带迁移模拟"""
        print("\n" + "="*60)
        print("Running Swarm Learning (SL) with Migration Simulation")
        print("="*60)

        algo = SwarmLearning(self.model_class, self.model_config, self.device,
                            self.learning_rate, self.local_epochs, enable_leader=True)

        if self.data_mode == 'sc2':
            history = self._run_algorithm_with_sc2_migration(algo, 'SL')
        else:
            algo.enable_migration_simulation(
                data_loader=self.data_loader,
                data_generator=self.data_generator,
                client_community=self.client_community,
                migration_interval=self.migration_interval,
                num_migrations=self.num_migrations
            )
            history = algo.train(self.data_loader, self.num_rounds, eval_interval=10)

        self.histories['SL'] = history

        result = {
            'final_accuracy': history['accuracy'][-1],
            'final_f1': history['f1'][-1],
            'best_accuracy': max(history['accuracy']),
            'best_f1': max(history['f1']),
            'convergence_round': MetricsCalculator.calculate_convergence_round(history),
            'comm_cost_gb': MetricsCalculator.calculate_communication_cost(
                'sl', self.num_clients, self.num_rounds, 1.0) / 1024,
        }

        self.results['SL'] = result
        print(f"SL - Final Acc: {result['final_accuracy']:.4f}, F1: {result['final_f1']:.4f}")

        return history, result

    def run_hierarchical_fl(self):
        """运行Hierarchical FL (HFL) - 带真实迁移模拟"""
        print("\n" + "="*60)
        print("Running Hierarchical FL (HFL) with Real Migration Simulation")
        print("="*60)

        algo = HierarchicalFL(self.model_class, self.model_config, self.device,
                             self.learning_rate, self.local_epochs,
                             num_edge_servers=5)

        client_ids = self.data_loader.get_client_ids()
        algo.initialize_models(client_ids)

        if self.data_mode == 'sc2':
            history = self._run_algorithm_with_sc2_migration(algo, 'HFL')
        else:
            algo.enable_migration_simulation(
                data_loader=self.data_loader,
                data_generator=self.data_generator,
                client_community=self.client_community,
                migration_interval=self.migration_interval,
                num_migrations=self.num_migrations
            )
            history = algo.train(self.data_loader, self.num_rounds, eval_interval=10)

        self.histories['HFL'] = history

        result = {
            'final_accuracy': history['accuracy'][-1],
            'final_f1': history['f1'][-1],
            'best_accuracy': max(history['accuracy']),
            'best_f1': max(history['f1']),
            'convergence_round': MetricsCalculator.calculate_convergence_round(history),
            'comm_cost_gb': MetricsCalculator.calculate_communication_cost(
                'hfl', self.num_clients, self.num_rounds, 1.0) / 1024,
        }

        self.results['HFL'] = result
        print(f"HFL - Final Acc: {result['final_accuracy']:.4f}, F1: {result['final_f1']:.4f}")

        return history, result

    def run_stsl(self):
        """运行ST-SL"""
        print("\n" + "="*60)
        print("Running ST-SL")
        print("="*60)

        algo = STSLAlgorithm(self.model_class, self.model_config, self.device,
                            self.learning_rate, self.local_epochs,
                            num_clients=self.num_clients,
                            branch_factor=3, tree_depth=4,
                            ctme_interval=5, similarity_threshold=0.8,
                            enable_ctme=False)

        migration_config = {
            'interval': self.migration_interval,
            'num_migrations': self.num_migrations
        }

        if self.data_mode == 'sc2':
            # SC2模式：使用自定义迁移逻辑
            history = self._run_stsl_with_sc2_migration(algo, migration_config)
        else:
            history = algo.train(self.data_loader, self.num_rounds, eval_interval=10,
                                enable_migration=True, migration_config=migration_config)

        self.histories['ST-SL'] = history

        result = {
            'final_accuracy': history['accuracy'][-1],
            'final_f1': history['f1'][-1],
            'best_accuracy': max(history['accuracy']),
            'best_f1': max(history['f1']),
            'convergence_round': MetricsCalculator.calculate_convergence_round(history),
            'comm_cost_gb': MetricsCalculator.calculate_communication_cost(
                'stsl', self.num_clients, self.num_rounds, 1.0) / 1024,
            'migration_count': history.get('migration_count', [0])[-1],
        }

        self.results['ST-SL'] = result
        print(f"ST-SL - Final Acc: {result['final_accuracy']:.4f}, F1: {result['final_f1']:.4f}")
        print(f"ST-SL - Tree Stats: {algo.get_tree_stats()}")
        print(f"ST-SL - CTME Stats: {algo.get_ctme_stats()}")

        return history, result

    def _run_algorithm_with_sc2_migration(self, algo, algo_name):
        """
        SC2模式下运行带迁移模拟的算法

        由于原始算法的迁移模拟依赖合成数据生成器，
        这里使用SC2数据加载器的特征交换迁移模拟。
        """
        from tqdm import tqdm
        import copy

        # 初始化
        if algo_name == 'FL':
            algo.initialize_global_model()
        elif algo_name == 'SL':
            client_ids = self.data_loader.get_client_ids()
            algo.initialize_client_models(client_ids)
        elif algo_name == 'HFL':
            pass  # 已经在调用前初始化

        history = {
            'rounds': [],
            'accuracy': [],
            'f1': [],
            'loss': [],
        }

        migrated_clients_set = set()

        for round_idx in range(1, self.num_rounds + 1):
            # 不在这里增加algo.round，train_round内部会自己增加
            client_ids = self.data_loader.get_client_ids()

            # SC2迁移模拟
            if round_idx % self.migration_interval == 0:
                available = [cid for cid in client_ids if cid not in migrated_clients_set]
                if len(available) < self.num_migrations:
                    migrated_clients_set.clear()
                    available = list(client_ids)

                migrants = random.sample(available, min(self.num_migrations, len(available)))
                for cid in migrants:
                    self._sc2_migrate_client(cid)
                    migrated_clients_set.add(cid)
                print(f"  [{algo_name}] Migration round {round_idx}: {len(migrants)} clients migrated: {migrants}")

            # 本地训练
            if algo_name == 'FL':
                metrics = algo.train_round(self.data_loader)
            elif algo_name == 'SL':
                metrics = algo.train_round(self.data_loader)
            elif algo_name == 'HFL':
                metrics = algo.train_round(self.data_loader)

            if round_idx % 10 == 0:
                history['rounds'].append(round_idx)
                history['accuracy'].append(metrics['global_accuracy'])
                history['f1'].append(metrics['global_f1'])
                history['loss'].append(metrics['avg_local_loss'])

                print(f"Round {round_idx}: Acc={metrics['global_accuracy']:.4f}, "
                      f"F1={metrics['global_f1']:.4f}, Loss={metrics['avg_local_loss']:.4f}")

        return history

    def _run_stsl_with_sc2_migration(self, algo, migration_config):
        """
        SC2模式下运行ST-SL算法，使用特征交换迁移模拟
        """
        from tqdm import tqdm

        # 初始化
        client_ids = self.data_loader.get_client_ids()
        algo.initialize(client_ids)

        migration_interval = migration_config.get('interval', 2)
        num_migrations = migration_config.get('num_migrations', 2)

        history = {
            'rounds': [],
            'accuracy': [],
            'f1': [],
            'loss': [],
            'migration_count': [],
        }

        migrated_clients_set = set()

        for round_idx in range(1, self.num_rounds + 1):
            # 手动递增algo.round，因为这里不使用algo.train_round()
            algo.round += 1

            # SC2迁移模拟
            if round_idx % migration_interval == 0:
                # 清除上一轮的迁移标记
                algo.migrated_clients.clear()

                # A -> B
                available_a = [cid for cid in algo.community_a
                              if algo.client_community.get(cid) == 'A' and cid not in migrated_clients_set]
                if available_a:
                    migrants_a = random.sample(available_a, min(num_migrations, len(available_a)))
                    for cid in migrants_a:
                        algo.client_community[cid] = 'B'
                        algo.community_a.remove(cid)
                        algo.community_b.append(cid)
                        algo.migrated_clients.add(cid)
                        algo.tree.client_types[cid] = algo.tree.NODE_TYPE_MIGRANT
                        algo.migration_count += 1
                        # SC2特征交换
                        self._sc2_migrate_client(cid)
                        migrated_clients_set.add(cid)

                # B -> A
                available_b = [cid for cid in range(25, 50)
                              if algo.client_community.get(cid) == 'B' and cid not in migrated_clients_set]
                if available_b:
                    migrants_b = random.sample(available_b, min(num_migrations, len(available_b)))
                    for cid in migrants_b:
                        algo.client_community[cid] = 'A'
                        algo.community_b.remove(cid)
                        algo.community_a.append(cid)
                        algo.migrated_clients.add(cid)
                        algo.tree.client_types[cid] = algo.tree.NODE_TYPE_MIGRANT
                        algo.migration_count += 1
                        # SC2特征交换
                        self._sc2_migrate_client(cid)
                        migrated_clients_set.add(cid)

                if len(migrants_a) + len(migrants_b) > 0:
                    print(f"  [ST-SL] Migration round {round_idx}: "
                          f"{len(migrants_a)} A->B, {len(migrants_b)} B->A")

            # 排除当轮迁移的客户端
            selected_clients = client_ids
            active_clients = [cid for cid in selected_clients
                              if cid not in algo.migrated_clients]

            # 本地训练
            import copy
            client_model_states = {}
            client_losses = {}
            client_weights = {}

            for client_id in tqdm(active_clients, desc=f"Round {round_idx} - ST-SL"):
                train_loader = self.data_loader.get_client_train_loader(client_id)
                data_size = len(train_loader.dataset)
                client_weights[client_id] = data_size

                model = algo.client_models[client_id]
                model, loss = algo.local_train(client_id, train_loader, model)
                client_losses[client_id] = loss
                client_model_states[client_id] = copy.deepcopy(model.state_dict())

            # CTME机制（在Section 3.3.1跨区域实验中默认禁用）
            if algo.enable_ctme and algo.ctme.should_trigger(algo.round):
                client_model_states = algo.ctme.execute_ctme(client_model_states, algo.tree)

            # 动态树聚合
            algo.aggregate(client_model_states, client_weights)

            # 保存Community聚合模型
            if algo.tree.root.model_state is not None:
                for community_name, community_ids in [('A', algo.community_a), ('B', algo.community_b)]:
                    comm_states = [client_model_states[cid] for cid in community_ids
                                  if cid in client_model_states]
                    if comm_states:
                        comm_weights = [client_weights.get(cid, 1.0) for cid in community_ids
                                       if cid in client_model_states]
                        algo.community_models[community_name] = algo.tree_aggregator._weighted_average(
                            comm_states, comm_weights)

            # 分发模型
            new_client_models = algo.distribute()
            algo.client_models = new_client_models

            # 评估
            metrics = algo._evaluate_clients(self.data_loader, selected_clients)
            metrics['avg_local_loss'] = sum(client_losses.values()) / len(client_losses)
            metrics['selected_clients'] = len(selected_clients)
            metrics['migration_count'] = algo.migration_count

            if round_idx % 10 == 0:
                history['rounds'].append(round_idx)
                history['accuracy'].append(metrics['global_accuracy'])
                history['f1'].append(metrics['global_f1'])
                history['loss'].append(metrics['avg_local_loss'])
                history['migration_count'].append(metrics['migration_count'])

                print(f"Round {round_idx}: Acc={metrics['global_accuracy']:.4f}, "
                      f"F1={metrics['global_f1']:.4f}, Loss={metrics['avg_local_loss']:.4f}, "
                      f"Migrations={metrics['migration_count']}")

        return history

    def run_all(self):
        """运行所有算法对比"""
        print("\n" + "="*60)
        print(f"Section 3.3.1: Cross-Region Generalization Experiment")
        print(f"Data Mode: {self.data_mode}")
        if self.data_mode == 'sc2':
            print(f"SC2 Data: {self.sc2_data_path}")
        print(f"Time-Series Prediction: {self.time_window} frames -> next 1 frame")
        print("="*60)

        # 准备数据
        self.prepare_data()

        # 运行各算法
        self.run_cnn2d_baseline()
        self.run_fedavg()
        self.run_swarm_learning()
        self.run_hierarchical_fl()
        self.run_stsl()

        # 生成报告
        self.analyzer.generate_report('Section_3_3_1', self.results, self.histories)

        return self.results, self.histories


def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=str, default='A', choices=['A', 'B', 'C'],
                       help='实验方案: A=基线, B=迁移频率对比, C=迁移数量对比')
    parser.add_argument('--migration_interval', type=int, default=2,
                       help='迁移间隔（轮数），方案B使用')
    parser.add_argument('--num_migrations', type=int, default=2,
                       help='每轮迁移客户端数量，方案C使用')
    parser.add_argument('--data_mode', type=str, default='synthetic',
                       choices=['synthetic', 'sc2'],
                       help='数据模式: synthetic=合成数据, sc2=DARPA SC2真实数据')
    parser.add_argument('--sc2_data_path', type=str,
                       default=None,
                       help='SC2数据集pickle文件路径（--data_mode 为 sc2 时必填）')
    args = parser.parse_args()

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 根据方案设置参数
    if args.scenario == 'A':
        num_rounds = 30
        migration_interval = 2
        num_migrations = 2
        results_dir = 'results/section_3_3_1/scenario_A'
    elif args.scenario == 'B':
        num_rounds = 30
        migration_interval = args.migration_interval
        num_migrations = 2
        results_dir = f'results/section_3_3_1/scenario_B_interval_{migration_interval}'
    elif args.scenario == 'C':
        num_rounds = 30
        migration_interval = 2
        num_migrations = args.num_migrations
        results_dir = f'results/section_3_3_1/scenario_C_migrations_{num_migrations}'

    # SC2模式下的结果目录
    if args.data_mode == 'sc2':
        results_dir = results_dir.replace('section_3_3_1', 'section_3_3_1_sc2')

    print(f"\n运行方案 {args.scenario} (data={args.data_mode}):")
    print(f"  - 迁移间隔: 每 {migration_interval} 轮")
    print(f"  - 迁移数量: 每轮 {num_migrations} 个客户端")
    print(f"  - 训练轮数: {num_rounds}")
    print(f"  - 本地epoch: 2")
    if args.data_mode == 'sc2':
        print(f"  - SC2数据: {args.sc2_data_path}")

    # 设置随机种子（保证实验可复现）
    SEED = 42
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    import numpy as np
    import random
    np.random.seed(SEED)
    random.seed(SEED)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print(f"Random seed: {SEED}")

    # 创建实验
    experiment = CrossRegionExperiment(
        num_clients=50,
        num_rounds=num_rounds,
        local_epochs=2,
        learning_rate=0.01,
        batch_size=32,
        device=device,
        results_dir=results_dir,
        time_window=60,
        data_mode=args.data_mode,
        sc2_data_path=args.sc2_data_path if args.data_mode == 'sc2' else None,
    )

    # 设置迁移参数
    experiment.migration_interval = migration_interval
    experiment.num_migrations = num_migrations

    # 运行实验
    results, histories = experiment.run_all()

    print("\n" + "="*60)
    print(f"方案 {args.scenario} 实验完成!")
    print(f"结果保存至: {results_dir}")
    print("="*60)


if __name__ == '__main__':
    main()
