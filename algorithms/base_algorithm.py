"""
算法基类
"""
import copy
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from abc import ABC, abstractmethod


class BaseAlgorithm(ABC):
    """联邦学习算法基类"""

    def __init__(self, model_class, model_config, device='cpu',
                 learning_rate=0.01, local_epochs=5, seed=42,
                 max_batches_per_client=None, eval_interval=1):
        """
        Args:
            model_class: 模型类
            model_config: 模型配置字典
            device: 计算设备
            learning_rate: 学习率
            local_epochs: 本地训练轮数
            seed: 随机种子，用于控制实验可复现性
            max_batches_per_client: 每客户端每轮最大 batch 数；None 表示跑完整 epoch
            eval_interval: 评估间隔（轮）
        """
        self.model_class = model_class
        self.model_config = model_config
        self.device = device
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs
        self.seed = seed
        self.max_batches_per_client = max_batches_per_client
        self.eval_interval = eval_interval
        self.global_model = None
        self.clients = {}
        self.round = 0

        # 收敛判据：最近 window 轮 validation F1 全部 >= min_f1 且方差 < var_threshold
        self.convergence_window = 5
        self.convergence_min_f1 = 0.5
        self.convergence_var_threshold = 0.01
        self.convergence_round = -1
        self._f1_window = deque(maxlen=self.convergence_window)

        # 设置确定性随机种子
        self._set_seed(seed)

    def _set_seed(self, seed):
        """统一设置 PyTorch、NumPy、Python 随机种子以及 CUDA/cuDNN 确定性。"""
        import random

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        np.random.seed(seed)
        random.seed(seed)

    def initialize_global_model(self):
        """初始化全局模型"""
        self.global_model = self.model_class(**self.model_config).to(self.device)
        return self.global_model

    def create_client_model(self):
        """创建客户端模型"""
        model = self.model_class(**self.model_config).to(self.device)
        if self.global_model is not None:
            model.load_state_dict(self.global_model.state_dict())
        return model

    def local_train(self, client_id, train_loader, model=None):
        """
        本地训练

        Args:
            client_id: 客户端 ID
            train_loader: 训练数据加载器
            model: 可选，使用指定的模型进行训练

        Returns:
            trained_model: 训练后的模型
            avg_loss: 平均损失
        """
        if model is None:
            model = self.create_client_model()

        model.train()
        optimizer = optim.SGD(model.parameters(), lr=self.learning_rate, momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        num_batches = 0

        for epoch in range(self.local_epochs):
            batch_count = 0
            for batch_idx, (data, target) in enumerate(train_loader):
                # 可选的每客户端 batch 上限；默认 None -> 完整 epoch
                if self.max_batches_per_client is not None and batch_count >= self.max_batches_per_client:
                    break

                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1
                batch_count += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return model, avg_loss

    def evaluate(self, model, test_loader):
        """
        评估模型

        Args:
            model: 待评估模型
            test_loader: 测试数据加载器

        Returns:
            accuracy: 准确率
            f1_score: F1分数
            loss: 损失
        """
        model.eval()
        criterion = nn.CrossEntropyLoss()

        correct = 0
        total = 0
        total_loss = 0.0
        num_batches = 0

        all_preds = []
        all_targets = []

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                loss = criterion(output, target)

                total_loss += loss.item()
                num_batches += 1

                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)

                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(target.cpu().numpy())

        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        # 计算F1分数
        f1_score = self._calculate_f1(all_preds, all_targets)

        return accuracy, f1_score, avg_loss

    def _calculate_f1(self, preds, targets):
        """计算F1分数"""
        from sklearn.metrics import f1_score
        try:
            return f1_score(targets, preds, average='weighted', zero_division=0)
        except Exception:
            # 如果没有sklearn，使用简单实现
            tp = sum(1 for p, t in zip(preds, targets) if p == t == 1)
            fp = sum(1 for p, t in zip(preds, targets) if p == 1 and t == 0)
            fn = sum(1 for p, t in zip(preds, targets) if p == 0 and t == 1)

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0

            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            return f1

    def check_convergence(self, f1, round_num):
        """检查是否满足收敛判据：连续 5 轮 F1>=0.5 且方差<0.01。"""
        self._f1_window.append(float(f1))
        if len(self._f1_window) < self.convergence_window:
            return False
        values = list(self._f1_window)
        if min(values) < self.convergence_min_f1:
            return False
        if np.var(values) >= self.convergence_var_threshold:
            return False
        self.convergence_round = round_num
        return True

    def evaluate_final(self, data_loader, client_ids=None):
        """在测试集上做唯一一次最终评估（默认按客户端模型平均）。"""
        if client_ids is None:
            client_ids = data_loader.get_client_ids()
        return self._evaluate_clients(data_loader, client_ids)

    def get_model_size_mb(self):
        """返回实际模型大小（MB，按当前 dtype 的参数字节数）。"""
        if self.global_model is not None:
            model = self.global_model
        else:
            model = self.create_client_model()
        num_params = sum(p.numel() for p in model.parameters())
        num_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        return num_params, num_bytes / (1024 * 1024)

    @abstractmethod
    def aggregate(self, client_models, client_weights=None):
        """
        聚合客户端模型

        Args:
            client_models: 客户端模型列表 [(client_id, model_state_dict), ...]
            client_weights: 客户端权重列表
        """
        pass

    @abstractmethod
    def train_round(self, data_loader, selected_clients=None):
        """
        执行一轮训练

        Args:
            data_loader: FederatedDataLoader实例
            selected_clients: 选中的客户端列表，None表示所有客户端

        Returns:
            metrics: 训练指标字典
        """
        pass

    def get_global_model_params(self):
        if self.global_model is None:
            return None
        return {name: param.clone().detach() for name, param in self.global_model.named_parameters()}

    def set_global_model_params(self, params):
        if self.global_model is not None:
            for name, param in self.global_model.named_parameters():
                if name in params:
                    param.data.copy_(params[name])
