"""
动态树层次图实现
ST-SL核心组件: 动态树层次图 (Dynamic Tree-Hierarchical Graph)
"""
import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import deque


class TreeNode:
    """树节点"""
    
    def __init__(self, node_id: int, level: int, parent=None):
        self.node_id = node_id
        self.level = level  # 节点层级 (0=根节点, 1=第一层, ...)
        self.parent = parent
        self.children: List['TreeNode'] = []
        self.clients: List[int] = []  # 分配给该节点的客户端ID列表
        self.model_state = None  # 节点模型状态
        self.performance_history = []  # 性能历史
        
    def add_child(self, child_node: 'TreeNode'):
        """添加子节点"""
        self.children.append(child_node)
        child_node.parent = self
        
    def add_client(self, client_id: int):
        """添加客户端"""
        if client_id not in self.clients:
            self.clients.append(client_id)
    
    def remove_client(self, client_id: int):
        """移除客户端"""
        if client_id in self.clients:
            self.clients.remove(client_id)
    
    def is_leaf(self) -> bool:
        """是否为叶节点"""
        return len(self.children) == 0
    
    def get_all_clients(self) -> List[int]:
        """获取该节点及其所有子节点的客户端"""
        all_clients = self.clients.copy()
        for child in self.children:
            all_clients.extend(child.get_all_clients())
        return all_clients
    
    def get_path_to_root(self) -> List['TreeNode']:
        """获取到根节点的路径"""
        path = [self]
        current = self
        while current.parent is not None:
            current = current.parent
            path.append(current)
        return path
    
    def get_siblings(self) -> List['TreeNode']:
        """获取兄弟节点"""
        if self.parent is None:
            return []
        return [child for child in self.parent.children if child != self]


class DynamicTree:
    """
    动态树层次图
    
    特点:
    - 层次化树结构
    - 动态调整以适应设备移动性
    - 支持5种节点类型 (Type 1-5)
    """
    
    # 节点类型定义 (论文Section 2.2.2)
    NODE_TYPE_STATIONARY = 1  # 始终在某个密集区域的SU
    NODE_TYPE_NEWCOMER = 2    # 新进入密集区域的SU
    NODE_TYPE_MIGRANT = 3     # 从一个密集区域迁移到另一个的SU
    NODE_TYPE_SPARSE_TO_DENSE = 4  # 从稀疏区域移动到密集区域的SU
    NODE_TYPE_DENSE_TO_SPARSE = 5  # 从密集区域移动到稀疏区域的SU
    
    def __init__(self, num_clients: int, branch_factor: int = 3, 
                 max_depth: int = 4, device: str = 'cpu'):
        """
        Args:
            num_clients: 客户端数量
            branch_factor: 分支因子 (每个节点最多子节点数)
            max_depth: 最大深度
            device: 计算设备
        """
        self.num_clients = num_clients
        self.branch_factor = branch_factor
        self.max_depth = max_depth
        self.device = device
        
        self.root: Optional[TreeNode] = None
        self.nodes: Dict[int, TreeNode] = {}  # 节点ID到节点的映射
        self.client_to_node: Dict[int, TreeNode] = {}  # 客户端到叶节点的映射
        self.node_counter = 0
        
        # 客户端状态跟踪
        self.client_types: Dict[int, int] = {}  # 客户端类型
        self.client_locations: Dict[int, str] = {}  # 客户端位置

        # 社区 -> 叶节点分支（迁移时把 client 重挂到目标社区的叶节点）
        self.community_leaves: Dict[str, List['TreeNode']] = {}
        
    def _get_next_node_id(self) -> int:
        """获取下一个节点ID"""
        node_id = self.node_counter
        self.node_counter += 1
        return node_id
    
    def build_tree(self):
        """构建树结构"""
        # 创建根节点
        self.root = TreeNode(self._get_next_node_id(), level=0)
        self.nodes[self.root.node_id] = self.root
        
        # 递归构建树
        self._build_subtree(self.root, current_depth=0)
        
        # 分配客户端到叶节点
        self._assign_clients_to_leaves()
        
    def _build_subtree(self, parent: TreeNode, current_depth: int):
        """递归构建子树"""
        if current_depth >= self.max_depth - 1:
            return
        
        # 计算需要的子节点数
        remaining_depth = self.max_depth - current_depth - 1
        max_clients_in_subtree = self.branch_factor ** remaining_depth
        
        # 创建子节点
        for i in range(self.branch_factor):
            child = TreeNode(self._get_next_node_id(), level=current_depth + 1, parent=parent)
            self.nodes[child.node_id] = child
            parent.add_child(child)
            
            # 递归构建
            self._build_subtree(child, current_depth + 1)
    
    def _assign_clients_to_leaves(self):
        """分配客户端到叶节点"""
        # 获取所有叶节点
        leaves = self.get_leaves()
        
        # 均匀分配客户端
        clients_per_leaf = self.num_clients // len(leaves)
        extra_clients = self.num_clients % len(leaves)
        
        client_id = 0
        for i, leaf in enumerate(leaves):
            num_clients_for_this_leaf = clients_per_leaf + (1 if i < extra_clients else 0)
            for _ in range(num_clients_for_this_leaf):
                if client_id < self.num_clients:
                    leaf.add_client(client_id)
                    self.client_to_node[client_id] = leaf
                    self.client_types[client_id] = self.NODE_TYPE_STATIONARY
                    client_id += 1
    
    def get_leaves(self) -> List[TreeNode]:
        """获取所有叶节点"""
        leaves = []
        queue = deque([self.root])
        
        while queue:
            node = queue.popleft()
            if node.is_leaf():
                leaves.append(node)
            else:
                queue.extend(node.children)
        
        return leaves
    
    def get_node_by_client(self, client_id: int) -> Optional[TreeNode]:
        """获取客户端所在的节点"""
        return self.client_to_node.get(client_id)
    
    def get_clients_in_subtree(self, node: TreeNode) -> List[int]:
        """获取子树中的所有客户端"""
        return node.get_all_clients()
    
    def migrate_client(self, client_id: int, new_node: TreeNode):
        """
        迁移客户端到新节点
        
        Args:
            client_id: 客户端ID
            new_node: 目标节点
        """
        old_node = self.client_to_node.get(client_id)
        if old_node:
            old_node.remove_client(client_id)
        
        new_node.add_client(client_id)
        self.client_to_node[client_id] = new_node
        
        # 更新客户端类型
        if old_node is None:
            self.client_types[client_id] = self.NODE_TYPE_NEWCOMER
        elif old_node == new_node:
            self.client_types[client_id] = self.NODE_TYPE_STATIONARY
        else:
            # 判断是否跨越密集/稀疏区域
            old_level = old_node.level
            new_level = new_node.level
            
            if old_level < new_level:  # 向叶子移动 (密集区域)
                self.client_types[client_id] = self.NODE_TYPE_SPARSE_TO_DENSE
            elif old_level > new_level:  # 向根移动 (稀疏区域)
                self.client_types[client_id] = self.NODE_TYPE_DENSE_TO_SPARSE
            else:
                self.client_types[client_id] = self.NODE_TYPE_MIGRANT
    
    def configure_communities(self, community_a: List[int], community_b: List[int]):
        """把叶节点按社区划分，供迁移时重挂载使用。

        只做最小可用映射：前半叶节点归 A，后半归 B，不做全局结构优化。
        """
        leaves = self.get_leaves()
        if not leaves:
            return
        half = len(leaves) // 2
        self.community_leaves = {
            'A': leaves[:half] if half > 0 else leaves,
            'B': leaves[half:] if half > 0 else leaves,
        }

    def remount_client(self, client_id: int, new_community: str):
        """迁移时把 client 重挂到目标社区分支的叶节点。

        选择目标社区中当前 client 数最少的叶节点，保持负载均衡；
        祖先节点的聚合在下一轮 aggregate_upward 中整体重算。
        """
        if not self.community_leaves or new_community not in self.community_leaves:
            self.client_types[client_id] = self.NODE_TYPE_MIGRANT
            return

        old_node = self.client_to_node.get(client_id)
        candidates = self.community_leaves[new_community]
        target = min(candidates, key=lambda node: (len(node.clients), node.node_id))

        if old_node is target:
            self.client_types[client_id] = self.NODE_TYPE_STATIONARY
            return

        if old_node is not None:
            old_node.remove_client(client_id)
        target.add_client(client_id)
        self.client_to_node[client_id] = target
        self.client_types[client_id] = self.NODE_TYPE_MIGRANT

    def get_representative_count(self) -> int:
        """跨层聚合代表数 m：默认取根节点分支数。"""
        return len(self.root.children) if self.root is not None else 0

    def update_tree_structure(self, client_performances: Dict[int, float]):
        """
        根据性能动态更新树结构
        
        Args:
            client_performances: 客户端性能 {client_id: performance}
        """
        # 计算每个节点的平均性能
        node_performances = {}
        for node in self.nodes.values():
            clients = node.get_all_clients()
            if clients:
                perf = sum(client_performances.get(cid, 0) for cid in clients) / len(clients)
                node_performances[node.node_id] = perf
                node.performance_history.append(perf)
        
        # 根据性能调整结构（简化实现）
        # 实际实现可能需要更复杂的逻辑
        
    def get_aggregation_path(self, client_id: int) -> List[TreeNode]:
        """
        获取客户端的聚合路径（从叶节点到根节点）
        
        Args:
            client_id: 客户端ID
            
        Returns:
            从叶节点到根节点的路径
        """
        node = self.client_to_node.get(client_id)
        if node is None:
            return []
        return node.get_path_to_root()
    
    def get_neighbors(self, client_id: int) -> List[int]:
        """
        获取邻居客户端（同节点的其他客户端）
        
        Args:
            client_id: 客户端ID
            
        Returns:
            邻居客户端ID列表
        """
        node = self.client_to_node.get(client_id)
        if node is None:
            return []
        return [cid for cid in node.clients if cid != client_id]
    
    def get_sibling_clients(self, client_id: int) -> List[int]:
        """
        获取兄弟节点的客户端
        
        Args:
            client_id: 客户端ID
            
        Returns:
            兄弟节点客户端ID列表
        """
        node = self.client_to_node.get(client_id)
        if node is None or node.parent is None:
            return []
        
        sibling_clients = []
        for sibling in node.parent.children:
            if sibling != node:
                sibling_clients.extend(sibling.clients)
        return sibling_clients
    
    def print_tree(self, node: TreeNode = None, indent: int = 0):
        """打印树结构"""
        if node is None:
            node = self.root
        
        print("  " * indent + f"Node {node.node_id} (Level {node.level}): Clients {node.clients}")
        for child in node.children:
            self.print_tree(child, indent + 1)
    
    def get_tree_stats(self) -> Dict:
        """获取树统计信息"""
        leaves = self.get_leaves()
        total_nodes = len(self.nodes)
        
        return {
            'total_nodes': total_nodes,
            'num_leaves': len(leaves),
            'max_depth': self.max_depth,
            'branch_factor': self.branch_factor,
            'clients_per_leaf_avg': self.num_clients / len(leaves) if leaves else 0,
        }


class DynamicTreeAggregator:
    """动态树聚合器"""
    
    def __init__(self, tree: DynamicTree, device: str = 'cpu'):
        self.tree = tree
        self.device = device
        
    def aggregate_upward(self, client_models: Dict[int, Dict], client_weights: Dict[int, float] = None):
        """
        自底向上聚合
        
        Args:
            client_models: 客户端模型 {client_id: model_state}
            client_weights: 客户端权重 {client_id: weight}
        """
        if client_weights is None:
            client_weights = {cid: 1.0 for cid in client_models.keys()}

        # 每轮聚合前清空所有节点的模型状态：
        # 本轮没有活跃 client 的叶节点不能再把上一轮的旧模型分发下去
        for node in self.tree.nodes.values():
            node.model_state = None

        # 叶节点聚合
        leaf_models = {}
        for leaf in self.tree.get_leaves():
            leaf_clients = leaf.clients
            if not leaf_clients:
                continue
            
            # 聚合该叶节点的客户端模型
            models_to_aggregate = []
            weights_to_aggregate = []
            for cid in leaf_clients:
                if cid in client_models:
                    models_to_aggregate.append(client_models[cid])
                    weights_to_aggregate.append(client_weights.get(cid, 1.0))
            
            if models_to_aggregate:
                leaf_models[leaf.node_id] = self._weighted_average(models_to_aggregate, weights_to_aggregate)
                leaf.model_state = leaf_models[leaf.node_id]
        
        # 向上聚合到根节点
        self._aggregate_node(self.tree.root, leaf_models)
    
    def _aggregate_node(self, node: TreeNode, child_models: Dict[int, Dict]) -> Dict:
        """递归聚合节点"""
        if node.is_leaf():
            return child_models.get(node.node_id, None)
        
        # 聚合子节点模型
        models_to_aggregate = []
        for child in node.children:
            child_model = self._aggregate_node(child, child_models)
            if child_model is not None:
                models_to_aggregate.append(child_model)
        
        if models_to_aggregate:
            node.model_state = self._weighted_average(models_to_aggregate, [1.0] * len(models_to_aggregate))
            return node.model_state
        return None
    
    def _weighted_average(self, models: List[Dict], weights: List[float]) -> Dict:
        """加权平均模型"""
        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]
        
        result = {}
        for key in models[0].keys():
            result[key] = torch.zeros_like(models[0][key], dtype=torch.float32)
            for model, weight in zip(models, normalized_weights):
                result[key] += weight * model[key].float().to(self.device)
        return result
    
    def distribute_downward(self, model_class, model_config):
        """
        自顶向下分发模型
        
        Returns:
            client_models: {client_id: model}
        """
        client_models = {}
        
        # 从根节点开始分发
        self._distribute_node(self.tree.root, self.tree.root.model_state, 
                             model_class, model_config, client_models)
        
        return client_models
    
    def _distribute_node(self, node: TreeNode, parent_model_state: Dict, 
                        model_class, model_config, client_models: Dict):
        """递归分发模型到节点"""
        # 如果节点有自己的模型状态，使用它；否则使用父节点状态
        current_state = node.model_state if node.model_state is not None else parent_model_state
        
        # 为客户端创建模型
        for client_id in node.clients:
            model = model_class(**model_config).to(self.device)
            if current_state is not None:
                model.load_state_dict(current_state)
            client_models[client_id] = model
        
        # 递归分发到子节点
        for child in node.children:
            self._distribute_node(child, current_state, model_class, model_config, client_models)
