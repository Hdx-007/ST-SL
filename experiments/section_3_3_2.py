"""
Section 3.3.2 跨周期泛化实验
跨周期泛化能力验证

时序预测版本：用过去60秒预测下一秒
"""
import os
import sys
import torch
import numpy as np
from typing import Dict

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.experiment_config import ExperimentConfig
from data.synthetic_generator import SyntheticDataGenerator, TimeSeriesDataset
from data.data_loader import TimeSeriesFederatedDataLoader
from models.cnn2d import CNN2D
from algorithms.fl.fedavg import FedAvg
from algorithms.sl.swarm_learning import SwarmLearning
from algorithms.hfl.hierarchical_fl import HierarchicalFL
from algorithms.stsl.stsl_algorithm import STSLCrossPeriod
from evaluation.metrics import MetricsCalculator
from evaluation.analyzer import ExperimentAnalyzer


class CrossPeriodExperiment:
    """
    Section 3.3.2 跨周期泛化实验

    实验设置:
    - 数据集: 2小时，包含两个完整周期
    - Period A: 1小时, high_activity_short
    - Period B: 1小时, low_activity_long
    - 切换点: 第50轮
    - 时序预测: 用过去60秒预测下一秒

    对比策略:
    - FL/SL/HFL: 顺序训练，单模型拟合所有特征
    - ST-SL: 独立训练专用模型M_A和M_B，动态切换
    """

    def __init__(self, num_clients=50, num_rounds=100, local_epochs=5,
                 learning_rate=0.01, batch_size=32, device='cpu',
                 results_dir='results', switch_round=50, time_window=60):
        self.num_clients = num_clients
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.device = device
        self.results_dir = results_dir
        self.switch_round = switch_round
        self.time_window = time_window

        # 数据生成器 - 使用时序预测
        self.data_generator = SyntheticDataGenerator(
            time_window=time_window, freq_bins=10, random_seed=42
        )

        # 模型配置 - 60秒时间窗口
        self.model_config = {
            'input_channels': 1,
            'num_classes': 2,
            'input_height': time_window,
            'input_width': 10,
            'dropout': 0.5
        }

        # 实验结果
        self.histories: Dict[str, Dict] = {}
        self.results: Dict[str, Dict] = {}

        # 分析器
        self.analyzer = ExperimentAnalyzer(results_dir)

    def prepare_data(self):
        """准备实验数据 - 时序预测版本"""
        print("Preparing cross-period time-series data...")

        # 生成跨周期时序数据
        cross_period_data = self.data_generator.generate_cross_period_data(
            num_clients=self.num_clients,
            sequence_length=10000,
            train_ratio=0.8,
            feature_variant=1
        )

        # Period A数据加载器
        self.data_loader_a = TimeSeriesFederatedDataLoader(
            cross_period_data['period_a']['train'],
            cross_period_data['period_a']['test'],
            batch_size=self.batch_size,
            time_window=self.time_window
        )

        # Period B数据加载器
        self.data_loader_b = TimeSeriesFederatedDataLoader(
            cross_period_data['period_b']['train'],
            cross_period_data['period_b']['test'],
            batch_size=self.batch_size,
            time_window=self.time_window
        )

        print(f"Data prepared: {self.num_clients} clients, 2 periods, time_window={self.time_window}")

    def run_fedavg_cross_period(self):
        """运行FedAvg跨周期实验（单模型）"""
        print("\n" + "="*60)
        print("Running FedAvg Cross-Period (Single Model)")
        print("="*60)

        algo = FedAvg(CNN2D, self.model_config, self.device,
                     self.learning_rate, self.local_epochs)

        # Period A训练
        print("Training on Period A...")
        history_a = algo.train(self.data_loader_a, self.switch_round, eval_interval=10)

        # Period B训练（继续训练）
        print("Training on Period B (continued)...")
        history_b = algo.train(self.data_loader_b, self.num_rounds - self.switch_round, eval_interval=10)

        # 合并历史
        history = {
            'rounds': history_a['rounds'] + [r + self.switch_round for r in history_b['rounds']],
            'accuracy': history_a['accuracy'] + history_b['accuracy'],
            'f1': history_a['f1'] + history_b['f1'],
            'loss': history_a['loss'] + history_b['loss'],
        }

        self.histories['FL'] = history

        # 计算Period B的F1
        period_b_f1 = history_b['f1'][-1] if history_b['f1'] else 0

        result = {
            'final_accuracy': history['accuracy'][-1],
            'final_f1': history['f1'][-1],
            'best_accuracy': max(history['accuracy']),
            'best_f1': max(history['f1']),
            'period_b_f1': period_b_f1,
            'convergence_round': MetricsCalculator.calculate_convergence_round(history),
            'comm_cost_gb': MetricsCalculator.calculate_communication_cost(
                'fl', self.num_clients, self.num_rounds, 1.0) / 1024,
        }

        self.results['FL'] = result
        print(f"FL - Final Acc: {result['final_accuracy']:.4f}, F1: {result['final_f1']:.4f}")
        print(f"FL - Period B F1: {period_b_f1:.4f}")

        return history, result

    def run_swarm_learning_cross_period(self):
        """运行Swarm Learning跨周期实验（单模型）"""
        print("\n" + "="*60)
        print("Running Swarm Learning Cross-Period (Single Model)")
        print("="*60)

        algo = SwarmLearning(CNN2D, self.model_config, self.device,
                            self.learning_rate, self.local_epochs)

        # Period A训练
        print("Training on Period A...")
        history_a = algo.train(self.data_loader_a, self.switch_round, eval_interval=10)

        # Period B训练（继续训练）
        print("Training on Period B (continued)...")
        history_b = algo.train(self.data_loader_b, self.num_rounds - self.switch_round, eval_interval=10)

        # 合并历史
        history = {
            'rounds': history_a['rounds'] + [r + self.switch_round for r in history_b['rounds']],
            'accuracy': history_a['accuracy'] + history_b['accuracy'],
            'f1': history_a['f1'] + history_b['f1'],
            'loss': history_a['loss'] + history_b['loss'],
        }

        self.histories['SL'] = history

        # 计算Period B的F1
        period_b_f1 = history_b['f1'][-1] if history_b['f1'] else 0

        result = {
            'final_accuracy': history['accuracy'][-1],
            'final_f1': history['f1'][-1],
            'best_accuracy': max(history['accuracy']),
            'best_f1': max(history['f1']),
            'period_b_f1': period_b_f1,
            'convergence_round': MetricsCalculator.calculate_convergence_round(history),
            'comm_cost_gb': MetricsCalculator.calculate_communication_cost(
                'sl', self.num_clients, self.num_rounds, 1.0) / 1024,
        }

        self.results['SL'] = result
        print(f"SL - Final Acc: {result['final_accuracy']:.4f}, F1: {result['final_f1']:.4f}")
        print(f"SL - Period B F1: {period_b_f1:.4f}")

        return history, result

    def run_hfl_cross_period(self):
        """运行HFL跨周期实验（单模型）"""
        print("\n" + "="*60)
        print("Running Hierarchical FL Cross-Period (Single Model)")
        print("="*60)

        algo = HierarchicalFL(CNN2D, self.model_config, self.device,
                             self.learning_rate, self.local_epochs,
                             num_edge_servers=5)

        # Period A训练
        print("Training on Period A...")
        history_a = algo.train(self.data_loader_a, self.switch_round, eval_interval=10)

        # Period B训练（继续训练）
        print("Training on Period B (continued)...")
        history_b = algo.train(self.data_loader_b, self.num_rounds - self.switch_round, eval_interval=10)

        # 合并历史
        history = {
            'rounds': history_a['rounds'] + [r + self.switch_round for r in history_b['rounds']],
            'accuracy': history_a['accuracy'] + history_b['accuracy'],
            'f1': history_a['f1'] + history_b['f1'],
            'loss': history_a['loss'] + history_b['loss'],
        }

        self.histories['HFL'] = history

        # 计算Period B的F1
        period_b_f1 = history_b['f1'][-1] if history_b['f1'] else 0

        result = {
            'final_accuracy': history['accuracy'][-1],
            'final_f1': history['f1'][-1],
            'best_accuracy': max(history['accuracy']),
            'best_f1': max(history['f1']),
            'period_b_f1': period_b_f1,
            'convergence_round': MetricsCalculator.calculate_convergence_round(history),
            'comm_cost_gb': MetricsCalculator.calculate_communication_cost(
                'hfl', self.num_clients, self.num_rounds, 1.0) / 1024,
        }

        self.results['HFL'] = result
        print(f"HFL - Final Acc: {result['final_accuracy']:.4f}, F1: {result['final_f1']:.4f}")
        print(f"HFL - Period B F1: {period_b_f1:.4f}")

        return history, result

    def run_stsl_cross_period(self):
        """运行ST-SL跨周期实验（专用模型）"""
        print("\n" + "="*60)
        print("Running ST-SL Cross-Period (Dedicated Models)")
        print("="*60)

        algo = STSLCrossPeriod(CNN2D, self.model_config, self.device,
                              self.learning_rate, self.local_epochs,
                              num_periods=2)

        # Period A训练
        print("Training on Period A (Model M_A)...")
        algo.set_period(0)
        history_a = algo.train(self.data_loader_a, self.switch_round, eval_interval=10)

        # 切换到Period B，使用专用模型
        print("Switching to Period B (Model M_B)...")
        algo.switch_period(1)
        history_b = algo.train(self.data_loader_b, self.num_rounds - self.switch_round, eval_interval=10)

        # 合并历史
        history = {
            'rounds': history_a['rounds'] + [r + self.switch_round for r in history_b['rounds']],
            'accuracy': history_a['accuracy'] + history_b['accuracy'],
            'f1': history_a['f1'] + history_b['f1'],
            'loss': history_a['loss'] + history_b['loss'],
        }

        self.histories['ST-SL'] = history

        # 计算Period B的F1
        period_b_f1 = history_b['f1'][-1] if history_b['f1'] else 0

        result = {
            'final_accuracy': history['accuracy'][-1],
            'final_f1': history['f1'][-1],
            'best_accuracy': max(history['accuracy']),
            'best_f1': max(history['f1']),
            'period_b_f1': period_b_f1,
            'convergence_round': MetricsCalculator.calculate_convergence_round(history),
            'comm_cost_gb': MetricsCalculator.calculate_communication_cost(
                'stsl', self.num_clients, self.num_rounds, 1.0) / 1024,
        }

        self.results['ST-SL'] = result
        print(f"ST-SL - Final Acc: {result['final_accuracy']:.4f}, F1: {result['final_f1']:.4f}")
        print(f"ST-SL - Period B F1: {period_b_f1:.4f}")

        return history, result

    def run_all(self):
        """运行所有算法对比"""
        print("\n" + "="*60)
        print("Section 3.3.2: Cross-Period Generalization Experiment")
        print("Time-Series Prediction: 60s -> next 1s")
        print("="*60)

        # 准备数据
        self.prepare_data()

        # 运行各算法
        self.run_fedavg_cross_period()
        self.run_swarm_learning_cross_period()
        self.run_hfl_cross_period()
        self.run_stsl_cross_period()

        # 生成报告
        self.analyzer.generate_report('Section_3_3_2', self.results, self.histories)

        # 打印Period B F1对比
        print("\n" + "="*60)
        print("Period B F1 Score Comparison (Key Metric from Table 6)")
        print("="*60)
        for algo_name, result in self.results.items():
            period_b_f1 = result.get('period_b_f1', 0)
            print(f"{algo_name:10s}: F1 = {period_b_f1:.4f}")
        print("="*60)

        return self.results, self.histories


def main():
    """主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 创建实验
    experiment = CrossPeriodExperiment(
        num_clients=50,
        num_rounds=100,
        local_epochs=5,
        learning_rate=0.01,
        batch_size=32,
        device=device,
        results_dir='results/section_3_3_2',
        switch_round=50,
        time_window=60
    )

    # 运行实验
    results, histories = experiment.run_all()

    print("\n" + "="*60)
    print("Experiment Completed!")
    print("="*60)


if __name__ == '__main__':
    main()
