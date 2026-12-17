"""
CTME机制实现
Cross-Temporal Model Ensemble (跨周期模型集成)
ST-SL核心组件
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque


class CTMEMechanism:
    """
    CTME机制: 跨周期模型集成
    
    功能:
    1. 固定间隔触发模型集成 (每CTME_INTERVAL轮)
    2. 基于模型相似度判断是否需要集成
    3. 执行模型参数插值融合
    
    触发条件:
    - 固定间隔触发
    - 模型相似度阈值判断 (默认0.8)
    """
    
    def __init__(self, interval: int = 5, similarity_threshold: float = 0.8, 
                 fusion_ratio: float = 0.5, device: str = 'cpu'):
        """
        Args:
            interval: CTME触发间隔（轮数）
            similarity_threshold: 相似度阈值
            fusion_ratio: 融合比例 (0-1)
            device: 计算设备
        """
        self.interval = interval
        self.similarity_threshold = similarity_threshold
        self.fusion_ratio = fusion_ratio
        self.device = device
        
        # 历史模型存储
        self.model_history: Dict[int, deque] = {}  # {client_id: deque of model_states}
        self.max_history_size = 3  # 保存最近3个模型
        
        # 统计信息
        self.trigger_count = 0
        self.fusion_count = 0
    
    def should_trigger(self, round_num: int) -> bool:
        """
        判断是否应该触发CTME
        
        Args:
            round_num: 当前轮数
            
        Returns:
            是否触发
        """
        return round_num > 0 and round_num % self.interval == 0
    
    def store_model(self, client_id: int, model_state: Dict):
        """
        存储客户端模型
        
        Args:
            client_id: 客户端ID
            model_state: 模型状态字典
        """
        if client_id not in self.model_history:
            self.model_history[client_id] = deque(maxlen=self.max_history_size)
        
        # 深拷贝模型状态
        state_copy = {k: v.clone().detach() for k, v in model_state.items()}
        self.model_history[client_id].append(state_copy)
    
    def compute_model_similarity(self, model1: Dict, model2: Dict) -> float:
        """
        计算两个模型的余弦相似度
        
        Args:
            model1: 模型1状态
            model2: 模型2状态
            
        Returns:
            余弦相似度 (-1 to 1)
        """
        # 将模型参数展平为向量
        vec1 = []
        vec2 = []
        
        for key in model1.keys():
            if key in model2:
                vec1.append(model1[key].flatten())
                vec2.append(model2[key].flatten())
        
        if not vec1:
            return 0.0
        
        vec1 = torch.cat(vec1)
        vec2 = torch.cat(vec2)
        
        # 计算余弦相似度
        cos_sim = torch.nn.functional.cosine_similarity(
            vec1.unsqueeze(0), vec2.unsqueeze(0)
        )
        
        return cos_sim.item()
    
    def fuse_models(self, model1: Dict, model2: Dict, ratio: float = None) -> Dict:
        """
        融合两个模型
        
        Args:
            model1: 模型1状态
            model2: 模型2状态
            ratio: 融合比例 (model1的比例)
            
        Returns:
            融合后的模型状态
        """
        if ratio is None:
            ratio = self.fusion_ratio
        
        fused_model = {}
        for key in model1.keys():
            if key in model2:
                fused_model[key] = ratio * model1[key].float() + (1 - ratio) * model2[key].float()
            else:
                fused_model[key] = model1[key].clone()
        
        return fused_model
    
    def execute_ctme(self, client_models: Dict[int, Dict], 
                    tree_structure: Optional['DynamicTree'] = None) -> Dict[int, Dict]:
        """
        执行CTME机制
        
        Args:
            client_models: 当前客户端模型 {client_id: model_state}
            tree_structure: 可选的树结构，用于选择相邻层节点
            
        Returns:
            融合后的模型 {client_id: model_state}
        """
        self.trigger_count += 1
        fused_models = {}
        
        for client_id, current_model in client_models.items():
            # 存储当前模型
            self.store_model(client_id, current_model)
            
            # 获取历史模型
            history = self.model_history.get(client_id, deque())
            
            if len(history) < 2:
                # 历史不足，不进行融合
                fused_models[client_id] = current_model
                continue
            
            # 获取上一个模型
            previous_model = list(history)[-2]
            
            # 计算相似度
            similarity = self.compute_model_similarity(current_model, previous_model)
            
            # 判断是否需要融合：高相似度时才融合，与注释保持一致
            if similarity >= self.similarity_threshold:
                # 相似度高于阈值，执行融合
                fused_model = self.fuse_models(current_model, previous_model)
                fused_models[client_id] = fused_model
                self.fusion_count += 1
            else:
                # 相似度不足，保持当前模型
                fused_models[client_id] = current_model
        
        # 如果提供了树结构，执行跨层融合
        if tree_structure is not None:
            fused_models = self._cross_layer_fusion(fused_models, tree_structure)
        
        return fused_models
    
    def _cross_layer_fusion(self, client_models: Dict[int, Dict], 
                           tree_structure: 'DynamicTree') -> Dict[int, Dict]:
        """
        跨层模型融合
        
        计算相邻层节点间模型余弦相似度，选择相似度高于阈值的节点对进行融合
        
        Args:
            client_models: 客户端模型
            tree_structure: 树结构
            
        Returns:
            融合后的模型
        """
        fused_models = client_models.copy()
        
        # 对每个客户端，检查其兄弟节点
        for client_id, model in client_models.items():
            node = tree_structure.get_node_by_client(client_id)
            if node is None or node.parent is None:
                continue
            
            # 获取兄弟节点
            siblings = node.get_siblings()
            
            # 累积高相似兄弟模型：以当前客户端模型为起点，每遇到一个高相似兄弟就做一次 0.5 加权融合
            fused_model = model
            fused_siblings = 0
            
            for sibling in siblings:
                for sibling_client_id in sibling.clients:
                    if sibling_client_id in client_models:
                        sibling_model = client_models[sibling_client_id]
                        
                        # 计算相似度
                        similarity = self.compute_model_similarity(model, sibling_model)
                        
                        # 如果相似度高于阈值，执行累积融合
                        if similarity > self.similarity_threshold:
                            fused_model = self.fuse_models(fused_model, sibling_model, 0.5)
                            fused_siblings += 1
            
            if fused_siblings > 0:
                fused_models[client_id] = fused_model
                self.fusion_count += 1
        
        return fused_models
    
    def get_stats(self) -> Dict:
        """获取CTME统计信息"""
        return {
            'trigger_count': self.trigger_count,
            'fusion_count': self.fusion_count,
            # 每次触发时的平均融合次数（客户端融合 + 跨层融合），不是比率
            'avg_fusions_per_trigger': self.fusion_count / max(self.trigger_count, 1),
            'interval': self.interval,
            'similarity_threshold': self.similarity_threshold,
        }


class CrossTemporalEnsemble:
    """
    跨周期模型集成器
    
    用于Section 3.3.2实验，管理不同周期的专用模型
    """
    
    def __init__(self, num_periods: int = 2, device: str = 'cpu'):
        """
        Args:
            num_periods: 周期数量
            device: 计算设备
        """
        self.num_periods = num_periods
        self.device = device
        
        # 每个周期的专用模型
        self.period_models: Dict[int, Dict] = {}  # {period_id: model_state}
        
        # 当前周期
        self.current_period = 0
        
        # 周期性能记录
        self.period_performance: Dict[int, List[float]] = {i: [] for i in range(num_periods)}
    
    def set_period(self, period_id: int):
        """设置当前周期"""
        self.current_period = period_id
    
    def store_period_model(self, period_id: int, model_state: Dict):
        """
        存储周期模型
        
        Args:
            period_id: 周期ID
            model_state: 模型状态
        """
        self.period_models[period_id] = {k: v.clone().detach() for k, v in model_state.items()}
    
    def get_period_model(self, period_id: int) -> Optional[Dict]:
        """获取周期模型"""
        return self.period_models.get(period_id)
    
    def ensemble_models(self, model_states: List[Dict], weights: List[float] = None) -> Dict:
        """
        集成多个模型
        
        Args:
            model_states: 模型状态列表
            weights: 权重列表
            
        Returns:
            集成后的模型
        """
        if not model_states:
            return None
        
        if weights is None:
            weights = [1.0 / len(model_states)] * len(model_states)
        
        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]
        
        ensemble_state = {}
        for key in model_states[0].keys():
            ensemble_state[key] = torch.zeros_like(model_states[0][key], dtype=torch.float32)
            for state, weight in zip(model_states, normalized_weights):
                ensemble_state[key] += weight * state[key].float().to(self.device)
        
        return ensemble_state
    
    def record_performance(self, period_id: int, performance: float):
        """记录周期性能"""
        self.period_performance[period_id].append(performance)
    
    def get_best_period_model(self) -> Tuple[int, Optional[Dict]]:
        """
        获取最佳周期模型
        
        Returns:
            (period_id, model_state)
        """
        best_period = 0
        best_performance = -float('inf')
        
        for period_id, performances in self.period_performance.items():
            if performances:
                avg_perf = sum(performances) / len(performances)
                if avg_perf > best_performance:
                    best_performance = avg_perf
                    best_period = period_id
        
        return best_period, self.period_models.get(best_period)
    
    def switch_model(self, new_period_id: int, current_model_state: Dict) -> Dict:
        """
        切换到新周期的模型
        
        Args:
            new_period_id: 新周期ID
            current_model_state: 当前模型状态
            
        Returns:
            切换后的模型状态
        """
        # 保存当前周期模型
        self.store_period_model(self.current_period, current_model_state)
        
        # 切换周期
        self.set_period(new_period_id)
        
        # 如果新周期有存储的模型，使用它；否则使用当前模型
        new_model = self.period_models.get(new_period_id)
        if new_model is not None:
            return new_model
        return current_model_state
