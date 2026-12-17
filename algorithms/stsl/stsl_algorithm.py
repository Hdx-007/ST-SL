"""
ST-SL主算法实现
Spatiotemporal Swarm Learning Algorithm
"""
import torch
import copy
from tqdm import tqdm
from typing import Dict, List, Optional
from ..base_algorithm import BaseAlgorithm
from .dynamic_tree import DynamicTree, DynamicTreeAggregator
from .ctme import CTMEMechanism, CrossTemporalEnsemble


class STSLAlgorithm(BaseAlgorithm):
    """
    ST-SL: 时空群体学习算法
    
    核心组件:
    1. 动态树层次图 (Dynamic Tree-Hierarchical Graph)
    2. CTME机制 (Cross-Temporal Model Ensemble)
    
    特点:
    - 结合空间层次结构和时间模型集成
    - 适应设备移动性
    - 处理长期频谱动态变化
    """
    
    def __init__(self, model_class, model_config, device='cpu', 
                 learning_rate=0.01, local_epochs=5,
                 num_clients=50, branch_factor=3, tree_depth=4,
                 ctme_interval=5, similarity_threshold=0.8, fusion_ratio=0.5,
                 enable_ctme=True, max_batches_per_client=None, eval_interval=1):
        """
        Args:
            num_clients: 客户端数量
            branch_factor: 树分支因子
            tree_depth: 树深度
            ctme_interval: CTME触发间隔
            similarity_threshold: 相似度阈值
            fusion_ratio: 融合比例
            enable_ctme: 是否启用CTME机制
        """
        super().__init__(model_class, model_config, device, learning_rate, local_epochs,
                         max_batches_per_client=max_batches_per_client,
                         eval_interval=eval_interval)
        
        self.num_clients = num_clients
        self.enable_ctme = enable_ctme
        
        # Community定义 (Section 3.3.1)
        # Community A: client 0-24, Community B: client 25-49
        self.community_a = list(range(0, 25))
        self.community_b = list(range(25, 50))
        self.client_community = {}
        for cid in self.community_a:
            self.client_community[cid] = 'A'
        for cid in self.community_b:
            self.client_community[cid] = 'B'
        
        # 迁移状态跟踪
        self.migrated_clients = set()  # 当轮迁移的客户端（标记为Type 3，不参与聚合）
        self.community_models = {}     # {community: aggregated_model_state}
        
        # 动态树
        self.tree = DynamicTree(
            num_clients=num_clients,
            branch_factor=branch_factor,
            max_depth=tree_depth,
            device=device
        )
        self.tree_aggregator = DynamicTreeAggregator(self.tree, device=device)
        
        # CTME机制
        self.ctme = CTMEMechanism(
            interval=ctme_interval,
            similarity_threshold=similarity_threshold,
            fusion_ratio=fusion_ratio,
            device=device
        )
        
        # 客户端模型
        self.client_models: Dict[int, torch.nn.Module] = {}
        
        # 统计信息
        self.migration_count = 0
        
    def initialize(self, client_ids: List[int]):
        """初始化ST-SL"""
        # 构建树结构，并登记社区分支（迁移时重挂载用）
        self.tree.build_tree()
        self.tree.configure_communities(self.community_a, self.community_b)
        
        # 初始化客户端模型
        for client_id in client_ids:
            self.client_models[client_id] = self.model_class(**self.model_config).to(self.device)
    
    def migrate_clients(self, migration_pairs: List[tuple]):
        """
        模拟客户端迁移
        
        Args:
            migration_pairs: 迁移对列表 [(client_id, target_node_id), ...]
        """
        for client_id, target_node_id in migration_pairs:
            target_node = self.tree.nodes.get(target_node_id)
            if target_node:
                self.tree.migrate_client(client_id, target_node)
                self.migration_count += 1
    
    def simulate_community_migration(self, num_migrations_per_direction: int = 1):
        """
        模拟Community间定向迁移 (Section 3.3.1)
        
        每2轮: num_migrations_per_direction个SU从A迁移到B,
        同时num_migrations_per_direction个SU从B迁移到A
        
        迁移规则:
        - 迁移后SU丢弃旧模型，从新社区的聚合模型重新初始化
        - 迁移后SU标记为Type 3（NODE_TYPE_MIGRANT，跨区域迁移），当轮不参与聚合
        
        Args:
            num_migrations_per_direction: 每个方向迁移的SU数量
        """
        import random
        
        # 清除上一轮的迁移标记
        self.migrated_clients.clear()
        
        # A -> B: 从Community A中随机选择SU迁移到B
        available_a = [cid for cid in self.community_a 
                       if self.client_community.get(cid) == 'A']
        if available_a:
            migrants_a_to_b = random.sample(available_a, 
                                             min(num_migrations_per_direction, len(available_a)))
            for cid in migrants_a_to_b:
                self.client_community[cid] = 'B'
                self.community_a.remove(cid)
                self.community_b.append(cid)
                self.migrated_clients.add(cid)                
                # 丢弃旧模型，从Community B的聚合模型重新初始化
                if cid in self.client_models:
                    if 'B' in self.community_models:
                        self.client_models[cid].load_state_dict(
                            copy.deepcopy(self.community_models['B']))
                    else:
                        # 如果B还没有聚合模型，创建新模型
                        self.client_models[cid] = self.model_class(**self.model_config).to(self.device)
                
                # 更新树中的节点类型，并把 client 重挂到新社区分支
                self.tree.remount_client(cid, self.client_community[cid])
                self.migration_count += 1
        
        # B -> A: 从Community B中随机选择SU迁移到A
        available_b = [cid for cid in range(25, 50) 
                       if self.client_community.get(cid) == 'B']
        if available_b:
            migrants_b_to_a = random.sample(available_b, 
                                             min(num_migrations_per_direction, len(available_b)))
            for cid in migrants_b_to_a:
                self.client_community[cid] = 'A'
                self.community_b.remove(cid)
                self.community_a.append(cid)
                self.migrated_clients.add(cid)
                
                # 丢弃旧模型，从Community A的聚合模型重新初始化
                if cid in self.client_models:
                    if 'A' in self.community_models:
                        self.client_models[cid].load_state_dict(
                            copy.deepcopy(self.community_models['A']))
                    else:
                        self.client_models[cid] = self.model_class(**self.model_config).to(self.device)
                
                # 更新树中的节点类型，并把 client 重挂到新社区分支
                self.tree.remount_client(cid, self.client_community[cid])
                self.migration_count += 1
    
    def aggregate(self, client_models: Dict[int, Dict], client_weights: Dict[int, float] = None):
        """
        ST-SL聚合: 使用动态树进行层次聚合
        
        Args:
            client_models: 客户端模型状态 {client_id: state_dict}
            client_weights: 客户端权重 {client_id: weight}
        """
        if client_weights is None:
            client_weights = {cid: 1.0 for cid in client_models.keys()}
        
        # 使用动态树聚合器进行自底向上聚合
        self.tree_aggregator.aggregate_upward(client_models, client_weights)
    
    def distribute(self):
        """
        自顶向下分发模型
        
        Returns:
            client_models: {client_id: model}
        """
        return self.tree_aggregator.distribute_downward(
            self.model_class, self.model_config
        )
    
    def train_round(self, data_loader, selected_clients: List[int] = None,
                   enable_migration: bool = False, migration_config: dict = None):
        """
        执行一轮ST-SL训练
        
        Args:
            data_loader: FederatedDataLoader实例
            selected_clients: 选中的客户端列表
            enable_migration: 是否启用迁移
            migration_config: 迁移配置
            
        Returns:
            metrics: 训练指标
        """
        self.round += 1
        client_ids = data_loader.get_client_ids()
        
        # 初始化（第一轮）
        if not self.client_models:
            self.initialize(client_ids)
        
        # 选择客户端
        if selected_clients is None:
            selected_clients = client_ids
        
        # 模拟迁移（Section 3.3.1实验）
        if enable_migration and migration_config:
            if self.round % migration_config.get('interval', 2) == 0:
                num_migrations = migration_config.get('num_migrations', 1)
                self.simulate_community_migration(num_migrations)
        
        # 排除当轮迁移的客户端（Type 3 不参与聚合）
        active_clients = [cid for cid in selected_clients 
                          if cid not in self.migrated_clients]
        
        # 本地训练
        client_model_states = {}
        client_losses = {}
        client_weights = {}
        
        for client_id in tqdm(active_clients, desc=f"Round {self.round} - ST-SL Local Training"):
            train_loader = data_loader.get_client_train_loader(client_id)
            
            # 获取数据量作为权重
            data_size = len(train_loader.dataset)
            client_weights[client_id] = data_size
            
            # 获取客户端模型
            model = self.client_models[client_id]
            
            # 本地训练
            model, loss = self.local_train(client_id, train_loader, model)
            client_losses[client_id] = loss
            
            # 保存模型状态
            client_model_states[client_id] = copy.deepcopy(model.state_dict())
        
        # CTME机制
        if self.enable_ctme and self.ctme.should_trigger(self.round):
            client_model_states = self.ctme.execute_ctme(client_model_states, self.tree)
        
        # 动态树聚合
        self.aggregate(client_model_states, client_weights)
        
        # 保存各Community的聚合模型（用于迁移时重新初始化）
        if self.tree.root.model_state is not None:
            # 按community分别保存聚合模型
            for community_name, community_ids in [('A', self.community_a), ('B', self.community_b)]:
                comm_states = [client_model_states[cid] for cid in community_ids 
                               if cid in client_model_states]
                if comm_states:
                    # 使用该community客户端模型的加权平均作为community模型
                    comm_weights = [client_weights.get(cid, 1.0) for cid in community_ids 
                                    if cid in client_model_states]
                    self.community_models[community_name] = self.tree_aggregator._weighted_average(
                        comm_states, comm_weights)
        
        # 分发模型到客户端
        new_client_models = self.distribute()
        self.client_models = new_client_models
        
        # 评估（使用所有客户端，包括迁移的）
        metrics = self._evaluate_clients(data_loader, selected_clients)
        metrics['avg_local_loss'] = sum(client_losses.values()) / len(client_losses)
        metrics['selected_clients'] = len(selected_clients)
        metrics['migration_count'] = self.migration_count
        
        return metrics
    
    def _evaluate_clients(self, data_loader, client_ids: List[int]):
        """评估客户端模型"""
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
    
    def train(self, data_loader, num_rounds: int, eval_interval: int = 1,
             enable_migration: bool = False, migration_config: dict = None):
        """
        完整训练流程
        
        Args:
            data_loader: FederatedDataLoader实例
            num_rounds: 训练轮数
            eval_interval: 评估间隔
            enable_migration: 是否启用迁移
            migration_config: 迁移配置
            
        Returns:
            history: 训练历史
        """
        # 初始化
        client_ids = data_loader.get_client_ids()
        self.initialize(client_ids)
        
        history = {
            'rounds': [],
            'accuracy': [],
            'f1': [],
            'loss': [],
            'migration_count': [],
        }
        
        for round_idx in range(1, num_rounds + 1):
            metrics = self.train_round(
                data_loader, 
                enable_migration=enable_migration,
                migration_config=migration_config
            )
            
            if round_idx % eval_interval == 0 or round_idx == num_rounds:
                history['rounds'].append(round_idx)
                history['accuracy'].append(metrics['global_accuracy'])
                history['f1'].append(metrics['global_f1'])
                history['loss'].append(metrics['avg_local_loss'])
                history['migration_count'].append(metrics['migration_count'])
                
                print(f"Round {round_idx}: Acc={metrics['global_accuracy']:.4f}, "
                      f"F1={metrics['global_f1']:.4f}, Loss={metrics['avg_local_loss']:.4f}, "
                      f"Migrations={metrics['migration_count']}")
            
            if self.check_convergence(metrics['global_f1'], round_idx):
                print(f"Converged at round {round_idx} (F1={metrics['global_f1']:.4f})")
                break
        
        return history
    
    def get_tree_stats(self):
        """获取树统计信息"""
        return self.tree.get_tree_stats()
    
    def get_ctme_stats(self):
        """获取CTME统计信息"""
        return self.ctme.get_stats()


class STSLCrossPeriod(BaseAlgorithm):
    """
    ST-SL跨周期版本（用于Section 3.3.2实验）
    
    特点:
    - 独立训练不同周期的专用模型
    - 动态切换模型（感知-判断-切换逻辑）
    - 使用动态树聚合（而非简单平均）
    """
    
    def __init__(self, model_class, model_config, device='cpu', 
                 learning_rate=0.01, local_epochs=5, num_periods=2,
                 branch_factor=3, tree_depth=4,
                 performance_window=5, performance_drop_threshold=0.05):
        super().__init__(model_class, model_config, device, learning_rate, local_epochs)
        
        self.num_periods = num_periods
        self.cross_temporal_ensemble = CrossTemporalEnsemble(num_periods, device)
        
        # 每个周期的客户端模型
        self.period_client_models: Dict[int, Dict[int, torch.nn.Module]] = {}
        
        # 当前周期
        self.current_period = 0
        
        # 动态树聚合器（用于层次聚合而非简单平均）
        self.tree = DynamicTree(
            num_clients=50,
            branch_factor=branch_factor,
            max_depth=tree_depth,
            device=device
        )
        self.tree_aggregator = DynamicTreeAggregator(self.tree, device=device)
        
        # 感知-判断-切换逻辑参数
        self.performance_window = performance_window  # 滑动窗口大小
        self.performance_drop_threshold = performance_drop_threshold  # 性能下降阈值
        self.period_performance_history: Dict[int, List[float]] = {i: [] for i in range(num_periods)}
        self.switch_count = 0
    
    def set_period(self, period_id: int):
        """设置当前周期"""
        self.current_period = period_id
        self.cross_temporal_ensemble.set_period(period_id)
    
    def initialize_period(self, period_id: int, client_ids: List[int]):
        """初始化周期的客户端模型"""
        self.period_client_models[period_id] = {}
        for client_id in client_ids:
            self.period_client_models[period_id][client_id] = self.model_class(**self.model_config).to(self.device)
    
    def train_round(self, data_loader, selected_clients: List[int] = None):
        """
        执行一轮训练（当前周期），包含感知-判断-切换逻辑
        
        Args:
            data_loader: FederatedDataLoader实例
            selected_clients: 选中的客户端列表
            
        Returns:
            metrics: 训练指标
        """
        self.round += 1
        client_ids = data_loader.get_client_ids()
        
        # 初始化（第一轮）
        if self.current_period not in self.period_client_models:
            self.initialize_period(self.current_period, client_ids)
            self.tree.build_tree()
        
        client_models = self.period_client_models[self.current_period]
        
        # 选择客户端
        if selected_clients is None:
            selected_clients = client_ids
        
        # 本地训练
        client_model_states = {}
        client_losses = {}
        client_weights = {}
        
        for client_id in tqdm(selected_clients, desc=f"Round {self.round} - Period {self.current_period}"):
            train_loader = data_loader.get_client_train_loader(client_id)
            
            # 获取数据量作为权重
            data_size = len(train_loader.dataset)
            client_weights[client_id] = data_size
            
            # 获取客户端模型
            model = client_models.get(client_id)
            if model is None:
                model = self.model_class(**self.model_config).to(self.device)
                client_models[client_id] = model
            
            # 本地训练
            model, loss = self.local_train(client_id, train_loader, model)
            client_losses[client_id] = loss
            
            # 保存模型状态
            client_model_states[client_id] = copy.deepcopy(model.state_dict())
        
        # 使用动态树聚合（而非简单平均）
        self.tree_aggregator.aggregate_upward(client_model_states, client_weights)
        
        # 从树分发模型
        new_models = self.tree_aggregator.distribute_downward(
            self.model_class, self.model_config
        )
        for client_id, model in new_models.items():
            client_models[client_id] = model
        
        # 评估
        metrics = self._evaluate_clients(data_loader, selected_clients)
        metrics['avg_local_loss'] = sum(client_losses.values()) / len(client_losses)
        metrics['selected_clients'] = len(selected_clients)
        
        # 记录性能到滑动窗口
        self.period_performance_history[self.current_period].append(
            metrics['global_accuracy']
        )
        self.cross_temporal_ensemble.record_performance(
            self.current_period, metrics['global_accuracy']
        )
        
        # 感知-判断-切换逻辑：监控滑动窗口准确率
        if self._should_switch_period():
            best_period = self._get_best_alternative_period()
            if best_period is not None and best_period != self.current_period:
                print(f"  [CTME] Performance drop detected! Switching from Period {self.current_period} to Period {best_period}")
                self.switch_period(best_period)
                self.switch_count += 1
        
        return metrics
    
    def _should_switch_period(self) -> bool:
        """
        感知-判断：检查是否需要切换周期
        
        通过监控滑动窗口准确率，如果性能显著下降则触发切换
        
        Returns:
            是否需要切换
        """
        history = self.period_performance_history[self.current_period]
        if len(history) < self.performance_window:
            return False
        
        # 计算最近窗口的平均准确率
        recent_window = history[-self.performance_window:]
        recent_avg = sum(recent_window) / len(recent_window)
        
        # 计算窗口之前的平均准确率
        if len(history) > self.performance_window:
            previous_window = history[-(2 * self.performance_window):-self.performance_window]
            previous_avg = sum(previous_window) / len(previous_window)
            
            # 如果性能下降超过阈值，触发切换
            if previous_avg - recent_avg > self.performance_drop_threshold:
                return True
        
        return False
    
    def _get_best_alternative_period(self) -> Optional[int]:
        """
        获取最佳替代周期
        
        Returns:
            最佳替代周期ID，如果没有则返回None
        """
        best_period = None
        best_perf = -float('inf')
        
        for period_id in range(self.num_periods):
            if period_id == self.current_period:
                continue
            
            history = self.period_performance_history[period_id]
            if history:
                avg_perf = sum(history) / len(history)
                if avg_perf > best_perf:
                    best_perf = avg_perf
                    best_period = period_id
        
        return best_period
    
    def aggregate(self, client_models, client_weights=None):
        """STSLCrossPeriod聚合: 使用动态树聚合"""
        if client_weights is None:
            client_weights = {cid: 1.0 for cid, _ in client_models}
        self.tree_aggregator.aggregate_upward(
            {cid: state for cid, state in client_models}, client_weights
        )
    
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
        history = {
            'rounds': [],
            'accuracy': [],
            'f1': [],
            'loss': [],
        }
        
        for round_idx in range(1, num_rounds + 1):
            metrics = self.train_round(data_loader)
            
            if round_idx % eval_interval == 0:
                history['rounds'].append(round_idx)
                history['accuracy'].append(metrics['global_accuracy'])
                history['f1'].append(metrics['global_f1'])
                history['loss'].append(metrics['avg_local_loss'])
                
                print(f"Round {round_idx}: Acc={metrics['global_accuracy']:.4f}, "
                      f"F1={metrics['global_f1']:.4f}, Loss={metrics['avg_local_loss']:.4f}")
        
        return history
    
    def _simple_aggregate(self, client_models: Dict[int, Dict], 
                         client_weights: Dict[int, float]) -> Dict:
        """简单加权聚合"""
        if not client_models:
            return {}
        
        total_weight = sum(client_weights.values())
        normalized_weights = {cid: w / total_weight for cid, w in client_weights.items()}
        
        aggregated_state = {}
        first_model = list(client_models.values())[0]
        
        for key in first_model.keys():
            aggregated_state[key] = torch.zeros_like(first_model[key], dtype=torch.float32)
            for client_id, state_dict in client_models.items():
                weight = normalized_weights.get(client_id, 1.0 / len(client_models))
                aggregated_state[key] += weight * state_dict[key].to(self.device)
        
        return aggregated_state
    
    def _evaluate_clients(self, data_loader, client_ids: List[int]):
        """评估客户端模型"""
        client_accs = []
        client_f1s = []
        
        client_models = self.period_client_models.get(self.current_period, {})
        
        for client_id in client_ids:
            test_loader = data_loader.get_client_test_loader(client_id)
            model = client_models.get(client_id)
            if model is not None:
                acc, f1, _ = self.evaluate(model, test_loader)
                client_accs.append(acc)
                client_f1s.append(f1)
        
        return {
            'global_accuracy': sum(client_accs) / len(client_accs) if client_accs else 0.0,
            'global_f1': sum(client_f1s) / len(client_f1s) if client_f1s else 0.0,
        }
    
    def switch_period(self, new_period: int):
        """
        切换到新周期
        
        1. 保存当前周期模型到CrossTemporalEnsemble
        2. 切换到新周期
        3. 如果有存储的模型则用它初始化，否则创建新模型
        
        Args:
            new_period: 新周期ID
        """
        # 保存当前周期模型
        client_models = self.period_client_models.get(self.current_period, {})
        if client_models:
            # 使用第一个客户端的模型作为周期模型代表
            first_client_id = list(client_models.keys())[0]
            self.cross_temporal_ensemble.store_period_model(
                self.current_period, 
                client_models[first_client_id].state_dict()
            )
        
        # 切换周期
        self.set_period(new_period)
        
        # 初始化新周期模型（如果还没有）
        if new_period not in self.period_client_models:
            # 如果有存储的模型，使用它初始化所有客户端
            stored_model = self.cross_temporal_ensemble.get_period_model(new_period)
            self.period_client_models[new_period] = {}
            
            # 需要从data_loader获取client_ids，这里使用已有的client列表
            # 从其他周期推断client_ids
            all_client_ids = set()
            for period_models in self.period_client_models.values():
                all_client_ids.update(period_models.keys())
            
            if not all_client_ids:
                # 如果没有其他周期的信息，使用默认范围
                all_client_ids = set(range(50))
            
            for client_id in all_client_ids:
                model = self.model_class(**self.model_config).to(self.device)
                if stored_model is not None:
                    model.load_state_dict(copy.deepcopy(stored_model))
                self.period_client_models[new_period][client_id] = model
        else:
            # 如果新周期已有模型，检查是否需要从存储的模型更新
            stored_model = self.cross_temporal_ensemble.get_period_model(new_period)
            if stored_model is not None:
                for client_id, model in self.period_client_models[new_period].items():
                    model.load_state_dict(copy.deepcopy(stored_model))
