"""
算法基类
"""
import torch
import torch.nn as nn
import torch.optim as optim
from abc import ABC, abstractmethod
from tqdm import tqdm


class BaseAlgorithm(ABC):
    """联邦学习算法基类"""
    
    def __init__(self, model_class, model_config, device='cpu', 
                 learning_rate=0.01, local_epochs=5, seed=42):
        """
        Args:
            model_class: 模型类
            model_config: 模型配置字典
            device: 计算设备
            learning_rate: 学习率
            local_epochs: 本地训练轮数
            seed: 随机种子，用于控制实验可复现性
        """
        self.model_class = model_class
        self.model_config = model_config
        self.device = device
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs
        self.seed = seed
        self.global_model = None
        self.clients = {}
        self.round = 0

        # 设置确定性随机种子
        self._set_seed(seed)

    def _set_seed(self, seed):
        """统一设置 PyTorch、NumPy、Python 随机种子以及 CUDA/cuDNN 确定性。"""
        import random
        import numpy as np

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
    
    def local_train(self, client_id, train_loader, model=None, max_batches_per_client=100):
        """
        本地训练 - 限制每客户端训练batch数以加快训练速度
        
        Args:
            client_id: 客户端ID
            train_loader: 训练数据加载器
            model: 可选，使用指定的模型进行训练
            max_batches_per_client: 每客户端最大训练batch数（默认100）
            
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
                # 限制每epoch的batch数
                if batch_count >= max_batches_per_client // self.local_epochs:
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
        except:
            # 如果没有sklearn，使用简单实现
            tp = sum(1 for p, t in zip(preds, targets) if p == t == 1)
            fp = sum(1 for p, t in zip(preds, targets) if p == 1 and t == 0)
            fn = sum(1 for p, t in zip(preds, targets) if p == 0 and t == 1)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            return f1
    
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
            data_loader: 数据加载器
            selected_clients: 选中的客户端列表，None表示所有客户端
            
        Returns:
            metrics: 训练指标字典
        """
        pass
    
    def get_global_model_params(self):
        """获取全局模型参数"""
        if self.global_model is None:
            return None
        return {name: param.clone().detach() for name, param in self.global_model.named_parameters()}
    
    def set_global_model_params(self, params):
        """设置全局模型参数"""
        if self.global_model is not None:
            for name, param in self.global_model.named_parameters():
                if name in params:
                    param.data.copy_(params[name])
