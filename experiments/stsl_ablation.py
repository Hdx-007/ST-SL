"""
ST-SL消融实验
验证各个核心组件的贡献
"""
import argparse
import sys
import torch
sys.path.insert(0, '.')

from experiments.section_3_3_1 import CrossRegionExperiment
from algorithms.stsl.stsl_algorithm import STSLAlgorithm


class STSLAblationNoCTME(STSLAlgorithm):
    """ST-SL变体: 无CTME机制，只有动态树"""
    
    def __init__(self, *args, **kwargs):
        # 禁用CTME
        kwargs['ctme_interval'] = 999999  # 设置一个很大的值，永不触发
        super().__init__(*args, **kwargs)
        
    def ctme_fusion(self):
        """跳过CTME融合"""
        pass


class STSLAblationNoDynamicTree(STSLAlgorithm):
    """ST-SL变体: 无动态树，只有CTME (类似FL+CTME)"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 禁用动态树调整
        self.enable_tree_adjustment = False
        
    def adjust_tree_structure(self, client_performances):
        """跳过树结构调整"""
        pass


class STSLAblationNoMigrationHandling(STSLAlgorithm):
    """ST-SL变体: 不处理迁移客户端 (迁移客户端正常参与聚合)"""
    
    def migrate_clients(self, migration_pairs):
        """迁移客户端，但不标记为Type 4"""
        for client_id, target_node_id in migration_pairs:
            target_node = self.tree.nodes.get(target_node_id)
            if target_node:
                # 找到客户端当前所在节点
                current_node = None
                for node in self.tree.nodes.values():
                    if client_id in node.clients:
                        current_node = node
                        break
                
                # 从当前节点移除
                if current_node:
                    current_node.remove_client(client_id)
                
                # 添加到目标节点（不标记为迁移状态）
                target_node.add_client(client_id)
                
                # 更新社区映射
                if target_node_id in [n.node_id for n in self.tree.get_community_a_nodes()]:
                    self.client_community[client_id] = 'A'
                else:
                    self.client_community[client_id] = 'B'
        
        # 不将迁移客户端加入migrated_clients集合
        # 这意味着它们会正常参与聚合


class STSLAblationExperiment(CrossRegionExperiment):
    """ST-SL消融实验类"""
    
    def __init__(self, ablation_mode='full', *args, **kwargs):
        """
        Args:
            ablation_mode: 'full', 'no_ctme', 'no_dynamic_tree', 'no_migration_handling'
        """
        self.ablation_mode = ablation_mode
        super().__init__(*args, **kwargs)
        # 设置迁移参数
        self.migration_interval = 2
        self.num_migrations = 2
        
    def run_stsl(self):
        """运行ST-SL消融变体"""
        print(f"\n{'='*60}")
        print(f"Running ST-SL Ablation: {self.ablation_mode}")
        print(f"{'='*60}")
        
        # 根据消融模式选择算法类
        if self.ablation_mode == 'no_ctme':
            algo_class = STSLAblationNoCTME
        elif self.ablation_mode == 'no_dynamic_tree':
            algo_class = STSLAblationNoDynamicTree
        elif self.ablation_mode == 'no_migration_handling':
            algo_class = STSLAblationNoMigrationHandling
        else:  # full
            algo_class = STSLAlgorithm
        
        # 创建算法实例
        algo = algo_class(
            self.model_class, self.model_config, self.device,
            self.learning_rate, self.local_epochs,
            num_clients=self.num_clients,
            branch_factor=3, tree_depth=4,
            ctme_interval=5, similarity_threshold=0.8, fusion_ratio=0.5
        )
        
        # 初始化
        client_ids = self.data_loader.get_client_ids()
        algo.initialize(client_ids)
        
        # 运行训练
        migration_config = {
            'interval': self.migration_interval,
            'num_migrations': self.num_migrations
        }
        if self.data_mode == 'sc2':
            history = self._run_stsl_with_sc2_migration(algo, migration_config)
        else:
            history = self._run_stsl_with_synthetic_migration(algo, migration_config)
        
        self.histories[f'ST-SL-{self.ablation_mode}'] = history
        
        # 保存结果
        final_acc = history['accuracy'][-1] if history['accuracy'] else 0
        final_f1 = history['f1'][-1] if history['f1'] else 0
        
        self.results[f'ST-SL-{self.ablation_mode}'] = {
            'accuracy': final_acc,
            'f1': final_f1,
            'history': history
        }
        
        print(f"\nST-SL-{self.ablation_mode} - Final Acc: {final_acc:.4f}, F1: {final_f1:.4f}")
        
        return history


def run_ablation_study(sc2_data_path=None):
    """运行完整的消融实验"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    ablation_modes = [
        'full',                    # 完整ST-SL
        'no_ctme',                 # 无CTME
        'no_dynamic_tree',         # 无动态树
        'no_migration_handling'    # 无迁移处理
    ]
    
    results = {}
    
    for mode in ablation_modes:
        print(f"\n{'='*60}")
        print(f"Running Ablation Mode: {mode}")
        print(f"{'='*60}")
        
        # 创建实验
        experiment = STSLAblationExperiment(
            ablation_mode=mode,
            num_clients=50,
            num_rounds=30,
            local_epochs=2,
            learning_rate=0.01,
            batch_size=32,
            device=device,
            results_dir=f'results/stsl_ablation/{mode}',
            time_window=60,
            data_mode='sc2',
            sc2_data_path=sc2_data_path
        )
        
        # 准备数据
        experiment._prepare_sc2_data()
        
        # 运行ST-SL消融变体
        experiment.run_stsl()
        
        # 保存结果
        results[mode] = {
            'accuracy': experiment.results[f'ST-SL-{mode}']['accuracy'],
            'f1': experiment.results[f'ST-SL-{mode}']['f1']
        }
    
    # 打印对比结果
    print(f"\n{'='*60}")
    print("ST-SL Ablation Study Results")
    print(f"{'='*60}")
    print(f"{'Mode':<30} {'Accuracy':<12} {'F1':<12}")
    print(f"{'-'*60}")
    
    baseline_acc = results['full']['accuracy']
    baseline_f1 = results['full']['f1']
    
    for mode in ablation_modes:
        acc = results[mode]['accuracy']
        f1 = results[mode]['f1']
        acc_drop = baseline_acc - acc
        f1_drop = baseline_f1 - f1
        
        mode_name = {
            'full': 'ST-SL (Full)',
            'no_ctme': 'w/o CTME',
            'no_dynamic_tree': 'w/o Dynamic Tree',
            'no_migration_handling': 'w/o Migration Handling'
        }[mode]
        
        print(f"{mode_name:<30} {acc:.4f}      {f1:.4f}")
        if mode != 'full':
            print(f"{'':<30} (-{acc_drop:.4f})    (-{f1_drop:.4f})")
    
    print(f"{'='*60}")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="ST-SL Ablation Study")
    parser.add_argument(
        '--sc2_data_path', type=str, default=None, required=True,
        help='Path to the DARPA SC2 pickle dataset file'
    )
    args = parser.parse_args()

    run_ablation_study(sc2_data_path=args.sc2_data_path)
