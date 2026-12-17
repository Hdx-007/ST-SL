"""
ST-SL消融实验实现
Ablation Study for ST-SL

消融变体:
1. ST-SL w/o Dynamic Tree: 使用简单平均聚合替代动态树层次聚合
2. ST-SL w/o CTME: 移除跨时间模型集成机制
3. ST-SL w/o Both: 同时移除动态树和CTME（相当于普通Swarm Learning）
"""
import torch
import copy
from tqdm import tqdm
from typing import Dict, List
from ..base_algorithm import BaseAlgorithm
from .dynamic_tree import DynamicTree, DynamicTreeAggregator
from .ctme import CTMEMechanism


class STSLWithoutDynamicTree(BaseAlgorithm):
    """
    ST-SL w/o Dynamic Tree
    
    保留CTME机制，但使用简单加权平均替代动态树层次聚合
    """
    
    def __init__(self, model_class, model_config, device='cpu', 
                 learning_rate=0.01, local_epochs=5, num_clients=50,
                 ctme_interval=5, similarity_threshold=0.8, fusion_ratio=0.5):
        super().__init__(model_class, model_config, device, learning_rate, local_epochs)
        
        self.num_clients = num_clients
        
        # Community定义
        self.community_a = list(range(0, 25))
        self.community_b = list(range(25, 50))
        self.client_community = {}
        for cid in self.community_a:
            self.client_community[cid] = 'A'
        for cid in self.community_b:
            self.client_community[cid] = 'B'
        
        self.migrated_clients = set()
        self.community_models = {}
        
        # 保留CTME机制
        self.ctme = CTMEMechanism(
            interval=ctme_interval,
            similarity_threshold=similarity_threshold,
            fusion_ratio=fusion_ratio,
            device=device
        )
        self.enable_ctme = True
        
        # 客户端模型
        self.client_models: Dict[int, torch.nn.Module] = {}
        self.migration_count = 0
    
    def initialize(self, client_ids: List[int]):
        """初始化客户端模型"""
        for client_id in client_ids:
            self.client_models[client_id] = self.model_class(**self.model_config).to(self.device)
    
    def simulate_community_migration(self, num_migrations_per_direction: int = 1):
        """模拟Community间定向迁移"""
        import random
        
        self.migrated_clients.clear()
        
        # A -> B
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
                
                if cid in self.client_models:
                    if 'B' in self.community_models:
                        self.client_models[cid].load_state_dict(
                            copy.deepcopy(self.community_models['B']))
                    else:
                        self.client_models[cid] = self.model_class(**self.model_config).to(self.device)
                
                self.migration_count += 1
        
        # B -> A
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
                
                if cid in self.client_models:
                    if 'A' in self.community_models:
                        self.client_models[cid].load_state_dict(
                            copy.deepcopy(self.community_models['A']))
                    else:
                        self.client_models[cid] = self.model_class(**self.model_config).to(self.device)
                
                self.migration_count += 1
    
    def simple_aggregate(self, client_models: Dict[int, Dict], client_weights: Dict[int, float]) -> Dict:
        """简单加权平均聚合（替代动态树）"""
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
    
    def distribute_to_clients(self, aggregated_state: Dict):
        """将聚合模型分发给所有客户端"""
        # 确保state_dict在正确的设备上
        for client_id in self.client_models.keys():
            device_state = {k: v.to(self.device) for k, v in aggregated_state.items()}
            self.client_models[client_id].load_state_dict(device_state)
    
    def train_round(self, data_loader, selected_clients: List[int] = None,
                   enable_migration: bool = False, migration_config: dict = None):
        """执行一轮训练"""
        self.round += 1
        client_ids = data_loader.get_client_ids()
        
        if not self.client_models:
            self.initialize(client_ids)
        
        if selected_clients is None:
            selected_clients = client_ids
        
        # 模拟迁移
        if enable_migration and migration_config:
            if self.round % migration_config.get('interval', 2) == 0:
                num_migrations = migration_config.get('num_migrations', 1)
                self.simulate_community_migration(num_migrations)
        
        active_clients = [cid for cid in selected_clients 
                          if cid not in self.migrated_clients]
        
        # 本地训练
        client_model_states = {}
        client_losses = {}
        client_weights = {}
        
        for client_id in tqdm(active_clients, desc=f"Round {self.round} - ST-SL w/o Tree"):
            train_loader = data_loader.get_client_train_loader(client_id)
            data_size = len(train_loader.dataset)
            client_weights[client_id] = data_size
            
            model = self.client_models[client_id]
            model, loss = self.local_train(client_id, train_loader, model)
            client_losses[client_id] = loss
            client_model_states[client_id] = copy.deepcopy(model.state_dict())
        
        # CTME机制（保留）
        if self.ctme.should_trigger(self.round):
            client_model_states = self.ctme.execute_ctme(client_model_states, tree_structure=None)
        
        # 简单聚合（替代动态树）
        aggregated_state = self.simple_aggregate(client_model_states, client_weights)
        
        # 保存Community模型
        if aggregated_state:
            for community_name, community_ids in [('A', self.community_a), ('B', self.community_b)]:
                comm_states = [client_model_states[cid] for cid in community_ids 
                               if cid in client_model_states]
                if comm_states:
                    comm_weights = [client_weights.get(cid, 1.0) for cid in community_ids 
                                    if cid in client_model_states]
                    total = sum(comm_weights)
                    norm_weights = [w/total for w in comm_weights]
                    
                    comm_state = {}
                    for key in comm_states[0].keys():
                        comm_state[key] = torch.zeros_like(comm_states[0][key], dtype=torch.float32)
                        for i, state in enumerate(comm_states):
                            comm_state[key] += norm_weights[i] * state[key].to(self.device)
                    self.community_models[community_name] = comm_state
        
        # 分发到客户端
        self.distribute_to_clients(aggregated_state)
        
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
        """完整训练流程"""
        client_ids = data_loader.get_client_ids()
        self.initialize(client_ids)
        
        history = {
            'rounds': [], 'accuracy': [], 'f1': [], 'loss': [], 'migration_count': [],
        }
        
        for round_idx in range(1, num_rounds + 1):
            metrics = self.train_round(
                data_loader, 
                enable_migration=enable_migration,
                migration_config=migration_config
            )
            
            if round_idx % eval_interval == 0:
                history['rounds'].append(round_idx)
                history['accuracy'].append(metrics['global_accuracy'])
                history['f1'].append(metrics['global_f1'])
                history['loss'].append(metrics['avg_local_loss'])
                history['migration_count'].append(metrics['migration_count'])
                
                print(f"Round {round_idx}: Acc={metrics['global_accuracy']:.4f}, "
                      f"F1={metrics['global_f1']:.4f}, Loss={metrics['avg_local_loss']:.4f}, "
                      f"Migrations={metrics['migration_count']}")

        return history

    def aggregate(self, client_models, client_weights=None):
        """聚合方法（实现抽象方法）"""
        if client_weights is None:
            client_weights = {cid: 1.0 for cid in client_models.keys()}
        aggregated_state = self.simple_aggregate(client_models, client_weights)
        return aggregated_state
    
    def get_ctme_stats(self):
        """获取CTME统计信息"""
        return self.ctme.get_stats()

    def aggregate(self, client_models, client_weights=None):
        """聚合方法（实现抽象方法）"""
        # 使用简单聚合
        if client_weights is None:
            client_weights = {cid: 1.0 for cid in client_models.keys()}
        aggregated_state = self.simple_aggregate(client_models, client_weights)
        return aggregated_state


class STSLWithoutCTME(BaseAlgorithm):
    """
    ST-SL w/o CTME
    
    保留动态树层次聚合，但移除CTME机制
    """
    
    def __init__(self, model_class, model_config, device='cpu', 
                 learning_rate=0.01, local_epochs=5, num_clients=50,
                 branch_factor=3, tree_depth=4):
        super().__init__(model_class, model_config, device, learning_rate, local_epochs)
        
        self.num_clients = num_clients
        
        # Community定义
        self.community_a = list(range(0, 25))
        self.community_b = list(range(25, 50))
        self.client_community = {}
        for cid in self.community_a:
            self.client_community[cid] = 'A'
        for cid in self.community_b:
            self.client_community[cid] = 'B'
        
        self.migrated_clients = set()
        self.community_models = {}
        
        # 动态树（保留）
        self.tree = DynamicTree(
            num_clients=num_clients,
            branch_factor=branch_factor,
            max_depth=tree_depth,
            device=device
        )
        self.tree_aggregator = DynamicTreeAggregator(self.tree, device=device)
        
        # 明确关闭CTME
        self.enable_ctme = False
        
        # 客户端模型
        self.client_models: Dict[int, torch.nn.Module] = {}
        self.migration_count = 0
    
    def initialize(self, client_ids: List[int]):
        """初始化"""
        self.tree.build_tree()
        self.tree.configure_communities(self.community_a, self.community_b)
        for client_id in client_ids:
            self.client_models[client_id] = self.model_class(**self.model_config).to(self.device)
    
    def simulate_community_migration(self, num_migrations_per_direction: int = 1):
        """模拟Community间定向迁移"""
        import random
        
        self.migrated_clients.clear()
        
        # A -> B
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
                
                if cid in self.client_models:
                    if 'B' in self.community_models:
                        self.client_models[cid].load_state_dict(
                            copy.deepcopy(self.community_models['B']))
                    else:
                        self.client_models[cid] = self.model_class(**self.model_config).to(self.device)
                
                self.tree.client_types[cid] = DynamicTree.NODE_TYPE_MIGRANT
                self.migration_count += 1
        
        # B -> A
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
                
                if cid in self.client_models:
                    if 'A' in self.community_models:
                        self.client_models[cid].load_state_dict(
                            copy.deepcopy(self.community_models['A']))
                    else:
                        self.client_models[cid] = self.model_class(**self.model_config).to(self.device)
                
                self.tree.client_types[cid] = DynamicTree.NODE_TYPE_MIGRANT
                self.migration_count += 1
    
    def train_round(self, data_loader, selected_clients: List[int] = None,
                   enable_migration: bool = False, migration_config: dict = None):
        """执行一轮训练"""
        self.round += 1
        client_ids = data_loader.get_client_ids()
        
        if not self.client_models:
            self.initialize(client_ids)
        
        if selected_clients is None:
            selected_clients = client_ids
        
        # 模拟迁移
        if enable_migration and migration_config:
            if self.round % migration_config.get('interval', 2) == 0:
                num_migrations = migration_config.get('num_migrations', 1)
                self.simulate_community_migration(num_migrations)
        
        active_clients = [cid for cid in selected_clients 
                          if cid not in self.migrated_clients]
        
        # 本地训练
        client_model_states = {}
        client_losses = {}
        client_weights = {}
        
        for client_id in tqdm(active_clients, desc=f"Round {self.round} - ST-SL w/o CTME"):
            train_loader = data_loader.get_client_train_loader(client_id)
            data_size = len(train_loader.dataset)
            client_weights[client_id] = data_size
            
            model = self.client_models[client_id]
            model, loss = self.local_train(client_id, train_loader, model)
            client_losses[client_id] = loss
            client_model_states[client_id] = copy.deepcopy(model.state_dict())
        
        # 移除CTME - 直接聚合，不执行CTME
        
        # 动态树聚合（保留）
        self.tree_aggregator.aggregate_upward(client_model_states, client_weights)
        
        # 保存Community模型
        if self.tree.root.model_state is not None:
            for community_name, community_ids in [('A', self.community_a), ('B', self.community_b)]:
                comm_states = [client_model_states[cid] for cid in community_ids 
                               if cid in client_model_states]
                if comm_states:
                    comm_weights = [client_weights.get(cid, 1.0) for cid in community_ids 
                                    if cid in client_model_states]
                    self.community_models[community_name] = self.tree_aggregator._weighted_average(
                        comm_states, comm_weights)
        
        # 分发模型
        new_client_models = self.tree_aggregator.distribute_downward(
            self.model_class, self.model_config
        )
        self.client_models = new_client_models
        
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
        """完整训练流程"""
        client_ids = data_loader.get_client_ids()
        self.initialize(client_ids)
        
        history = {
            'rounds': [], 'accuracy': [], 'f1': [], 'loss': [], 'migration_count': [],
        }
        
        for round_idx in range(1, num_rounds + 1):
            metrics = self.train_round(
                data_loader, 
                enable_migration=enable_migration,
                migration_config=migration_config
            )
            
            if round_idx % eval_interval == 0:
                history['rounds'].append(round_idx)
                history['accuracy'].append(metrics['global_accuracy'])
                history['f1'].append(metrics['global_f1'])
                history['loss'].append(metrics['avg_local_loss'])
                history['migration_count'].append(metrics['migration_count'])
                
                print(f"Round {round_idx}: Acc={metrics['global_accuracy']:.4f}, "
                      f"F1={metrics['global_f1']:.4f}, Loss={metrics['avg_local_loss']:.4f}, "
                      f"Migrations={metrics['migration_count']}")
        
        return history
    
    def get_tree_stats(self):
        """获取树统计信息"""
        return self.tree.get_tree_stats()

    def aggregate(self, client_models, client_weights=None):
        """聚合方法（实现抽象方法）"""
        if client_weights is None:
            client_weights = {cid: 1.0 for cid in client_models.keys()}
        self.tree_aggregator.aggregate_upward(client_models, client_weights)

    def distribute(self):
        """把根节点模型自顶向下分发给所有客户端（与主实验 ST-SL 保持一致）"""
        return self.tree_aggregator.distribute_downward(
            self.model_class, self.model_config
        )


class STSLWithoutMigrationHandling(BaseAlgorithm):
    """
    ST-SL w/o Migration Handling
    
    保留动态树层次聚合和CTME机制，但不处理迁移
    - 迁移发生时，客户端不丢弃旧模型
    - 不从新社区的聚合模型重新初始化
    - 不标记迁移客户端为Type 4
    """
    
    def __init__(self, model_class, model_config, device='cpu', 
                 learning_rate=0.01, local_epochs=5, num_clients=50,
                 branch_factor=3, tree_depth=4,
                 ctme_interval=5, similarity_threshold=0.8, fusion_ratio=0.5):
        super().__init__(model_class, model_config, device, learning_rate, local_epochs)
        
        self.num_clients = num_clients
        
        # Community定义
        self.community_a = list(range(0, 25))
        self.community_b = list(range(25, 50))
        self.client_community = {}
        for cid in self.community_a:
            self.client_community[cid] = 'A'
        for cid in self.community_b:
            self.client_community[cid] = 'B'
        
        self.migrated_clients = set()
        self.community_models = {}
        
        # 动态树（保留）
        self.tree = DynamicTree(
            num_clients=num_clients,
            branch_factor=branch_factor,
            max_depth=tree_depth,
            device=device
        )
        self.tree_aggregator = DynamicTreeAggregator(self.tree, device=device)
        
        # CTME机制（保留）
        self.ctme = CTMEMechanism(
            interval=ctme_interval,
            similarity_threshold=similarity_threshold,
            fusion_ratio=fusion_ratio,
            device=device
        )
        self.enable_ctme = True
        
        # 客户端模型
        self.client_models: Dict[int, torch.nn.Module] = {}
        self.migration_count = 0
    
    def initialize(self, client_ids: List[int]):
        """初始化"""
        self.tree.build_tree()
        self.tree.configure_communities(self.community_a, self.community_b)
        for client_id in client_ids:
            self.client_models[client_id] = self.model_class(**self.model_config).to(self.device)
    
    def simulate_community_migration(self, num_migrations_per_direction: int = 1):
        """
        模拟Community间定向迁移 - 但不处理迁移
        
        与完整ST-SL的区别：
        - 只更新社区归属，不重置模型
        - 不标记为Type 4
        - 客户端继续参与聚合
        """
        import random
        
        self.migrated_clients.clear()
        
        # A -> B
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
                
                # 不重置模型！保留原有模型
                # 不标记为Type 4，客户端继续正常参与聚合
                
                self.migration_count += 1
        
        # B -> A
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
                
                # 不重置模型！保留原有模型
                # 不标记为Type 4
                
                self.migration_count += 1
    
    def train_round(self, data_loader, selected_clients: List[int] = None,
                   enable_migration: bool = False, migration_config: dict = None):
        """执行一轮训练 - 所有客户端都参与，包括迁移的"""
        self.round += 1
        client_ids = data_loader.get_client_ids()
        
        if not self.client_models:
            self.initialize(client_ids)
        
        if selected_clients is None:
            selected_clients = client_ids
        
        # 模拟迁移
        if enable_migration and migration_config:
            if self.round % migration_config.get('interval', 2) == 0:
                num_migrations = migration_config.get('num_migrations', 1)
                self.simulate_community_migration(num_migrations)
        
        # 关键区别：所有客户端都参与，包括迁移的客户端
        # 不排除self.migrated_clients
        active_clients = selected_clients
        
        # 本地训练
        client_model_states = {}
        client_losses = {}
        client_weights = {}
        
        for client_id in tqdm(active_clients, desc=f"Round {self.round} - ST-SL w/o Migration Handling"):
            train_loader = data_loader.get_client_train_loader(client_id)
            data_size = len(train_loader.dataset)
            client_weights[client_id] = data_size
            
            model = self.client_models[client_id]
            model, loss = self.local_train(client_id, train_loader, model)
            client_losses[client_id] = loss
            client_model_states[client_id] = copy.deepcopy(model.state_dict())
        
        # CTME机制（保留）
        if self.ctme.should_trigger(self.round):
            client_model_states = self.ctme.execute_ctme(client_model_states, self.tree)
        
        # 动态树聚合（保留）
        self.tree_aggregator.aggregate_upward(client_model_states, client_weights)
        
        # 保存Community模型
        if self.tree.root.model_state is not None:
            for community_name, community_ids in [('A', self.community_a), ('B', self.community_b)]:
                comm_states = [client_model_states[cid] for cid in community_ids 
                               if cid in client_model_states]
                if comm_states:
                    comm_weights = [client_weights.get(cid, 1.0) for cid in community_ids 
                                    if cid in client_model_states]
                    self.community_models[community_name] = self.tree_aggregator._weighted_average(
                        comm_states, comm_weights)
        
        # 分发模型
        new_client_models = self.tree_aggregator.distribute_downward(
            self.model_class, self.model_config
        )
        self.client_models = new_client_models
        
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
        """完整训练流程"""
        client_ids = data_loader.get_client_ids()
        self.initialize(client_ids)
        
        history = {
            'rounds': [], 'accuracy': [], 'f1': [], 'loss': [], 'migration_count': [],
        }
        
        for round_idx in range(1, num_rounds + 1):
            metrics = self.train_round(
                data_loader, 
                enable_migration=enable_migration,
                migration_config=migration_config
            )
            
            if round_idx % eval_interval == 0:
                history['rounds'].append(round_idx)
                history['accuracy'].append(metrics['global_accuracy'])
                history['f1'].append(metrics['global_f1'])
                history['loss'].append(metrics['avg_local_loss'])
                history['migration_count'].append(metrics['migration_count'])
                
                print(f"Round {round_idx}: Acc={metrics['global_accuracy']:.4f}, "
                      f"F1={metrics['global_f1']:.4f}, Loss={metrics['avg_local_loss']:.4f}, "
                      f"Migrations={metrics['migration_count']}")
        
        return history
    
    def get_tree_stats(self):
        """获取树统计信息"""
        return self.tree.get_tree_stats()

    def get_ctme_stats(self):
        """获取CTME统计信息"""
        return self.ctme.get_stats()

    def aggregate(self, client_models, client_weights=None):
        """聚合方法（实现抽象方法）"""
        if client_weights is None:
            client_weights = {cid: 1.0 for cid in client_models.keys()}
        self.tree_aggregator.aggregate_upward(client_models, client_weights)

    def distribute(self):
        """把根节点模型自顶向下分发给所有客户端（与主实验 ST-SL 保持一致）"""
        return self.tree_aggregator.distribute_downward(
            self.model_class, self.model_config
        )


class STSLWithoutBoth(BaseAlgorithm):
    """
    ST-SL w/o Both (Dynamic Tree + CTME)
    
    同时移除动态树和CTME，相当于普通Swarm Learning
    但保留Community迁移模拟逻辑
    """
    
    def __init__(self, model_class, model_config, device='cpu', 
                 learning_rate=0.01, local_epochs=5, num_clients=50):
        super().__init__(model_class, model_config, device, learning_rate, local_epochs)
        
        self.num_clients = num_clients
        
        # Community定义
        self.community_a = list(range(0, 25))
        self.community_b = list(range(25, 50))
        self.client_community = {}
        for cid in self.community_a:
            self.client_community[cid] = 'A'
        for cid in self.community_b:
            self.client_community[cid] = 'B'
        
        self.migrated_clients = set()
        self.community_models = {}
        
        # 客户端模型
        self.client_models: Dict[int, torch.nn.Module] = {}
        self.migration_count = 0
    
    def initialize(self, client_ids: List[int]):
        """初始化客户端模型"""
        for client_id in client_ids:
            self.client_models[client_id] = self.model_class(**self.model_config).to(self.device)
    
    def simulate_community_migration(self, num_migrations_per_direction: int = 1):
        """模拟Community间定向迁移"""
        import random
        
        self.migrated_clients.clear()
        
        # A -> B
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
                
                if cid in self.client_models:
                    if 'B' in self.community_models:
                        self.client_models[cid].load_state_dict(
                            copy.deepcopy(self.community_models['B']))
                    else:
                        self.client_models[cid] = self.model_class(**self.model_config).to(self.device)
                
                self.migration_count += 1
        
        # B -> A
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
                
                if cid in self.client_models:
                    if 'A' in self.community_models:
                        self.client_models[cid].load_state_dict(
                            copy.deepcopy(self.community_models['A']))
                    else:
                        self.client_models[cid] = self.model_class(**self.model_config).to(self.device)
                
                self.migration_count += 1
    
    def simple_aggregate(self, client_models: Dict[int, Dict], client_weights: Dict[int, float]) -> Dict:
        """简单加权平均聚合"""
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
    
    def distribute_to_clients(self, aggregated_state: Dict):
        """将聚合模型分发给所有客户端"""
        for client_id in self.client_models.keys():
            device_state = {k: v.to(self.device) for k, v in aggregated_state.items()}
            self.client_models[client_id].load_state_dict(device_state)
    
    def train_round(self, data_loader, selected_clients: List[int] = None,
                   enable_migration: bool = False, migration_config: dict = None):
        """执行一轮训练"""
        self.round += 1
        client_ids = data_loader.get_client_ids()
        
        if not self.client_models:
            self.initialize(client_ids)
        
        if selected_clients is None:
            selected_clients = client_ids
        
        # 模拟迁移
        if enable_migration and migration_config:
            if self.round % migration_config.get('interval', 2) == 0:
                num_migrations = migration_config.get('num_migrations', 1)
                self.simulate_community_migration(num_migrations)
        
        active_clients = [cid for cid in selected_clients 
                          if cid not in self.migrated_clients]
        
        # 本地训练
        client_model_states = {}
        client_losses = {}
        client_weights = {}
        
        for client_id in tqdm(active_clients, desc=f"Round {self.round} - ST-SL w/o Both"):
            train_loader = data_loader.get_client_train_loader(client_id)
            data_size = len(train_loader.dataset)
            client_weights[client_id] = data_size
            
            model = self.client_models[client_id]
            model, loss = self.local_train(client_id, train_loader, model)
            client_losses[client_id] = loss
            client_model_states[client_id] = copy.deepcopy(model.state_dict())
        
        # 简单聚合（无动态树，无CTME）
        aggregated_state = self.simple_aggregate(client_model_states, client_weights)
        
        # 保存Community模型
        if aggregated_state:
            for community_name, community_ids in [('A', self.community_a), ('B', self.community_b)]:
                comm_states = [client_model_states[cid] for cid in community_ids 
                               if cid in client_model_states]
                if comm_states:
                    comm_weights = [client_weights.get(cid, 1.0) for cid in community_ids 
                                    if cid in client_model_states]
                    total = sum(comm_weights)
                    norm_weights = [w/total for w in comm_weights]
                    
                    comm_state = {}
                    for key in comm_states[0].keys():
                        comm_state[key] = torch.zeros_like(comm_states[0][key], dtype=torch.float32)
                        for i, state in enumerate(comm_states):
                            comm_state[key] += norm_weights[i] * state[key].to(self.device)
                    self.community_models[community_name] = comm_state
        
        # 分发到客户端
        self.distribute_to_clients(aggregated_state)
        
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
        """完整训练流程"""
        client_ids = data_loader.get_client_ids()
        self.initialize(client_ids)
        
        history = {
            'rounds': [], 'accuracy': [], 'f1': [], 'loss': [], 'migration_count': [],
        }
        
        for round_idx in range(1, num_rounds + 1):
            metrics = self.train_round(
                data_loader, 
                enable_migration=enable_migration,
                migration_config=migration_config
            )
            
            if round_idx % eval_interval == 0:
                history['rounds'].append(round_idx)
                history['accuracy'].append(metrics['global_accuracy'])
                history['f1'].append(metrics['global_f1'])
                history['loss'].append(metrics['avg_local_loss'])
                history['migration_count'].append(metrics['migration_count'])
                
                print(f"Round {round_idx}: Acc={metrics['global_accuracy']:.4f}, "
                      f"F1={metrics['global_f1']:.4f}, Loss={metrics['avg_local_loss']:.4f}, "
                      f"Migrations={metrics['migration_count']}")
        
        return history
