"""
实验分析器
用于生成对比结果表格和图表
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List


class ExperimentAnalyzer:
    """实验分析器"""
    
    def __init__(self, results_dir='results'):
        self.results_dir = results_dir
        self.figures_dir = os.path.join(results_dir, 'figures')
        self.tables_dir = os.path.join(results_dir, 'tables')
        
        # 创建目录
        os.makedirs(self.figures_dir, exist_ok=True)
        os.makedirs(self.tables_dir, exist_ok=True)
        
        # 设置样式
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
    
    def plot_training_curves(self, histories: Dict[str, Dict], metric='accuracy', 
                            save_path=None, title=None):
        """
        绘制训练曲线
        
        Args:
            histories: 训练历史字典 {algorithm_name: history}
            metric: 指标名称 ('accuracy', 'f1', 'loss')
            save_path: 保存路径
            title: 图表标题
        """
        plt.figure(figsize=(10, 6))
        
        for algo_name, history in histories.items():
            if metric in history and 'rounds' in history:
                plt.plot(history['rounds'], history[metric], 
                        marker='o', label=algo_name, linewidth=2, markersize=4)
        
        plt.xlabel('Round', fontsize=12)
        plt.ylabel(metric.capitalize(), fontsize=12)
        plt.title(title or f'Training {metric.capitalize()} Comparison', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")
        else:
            save_path = os.path.join(self.figures_dir, f'training_{metric}.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")
        
        plt.close()
    
    def plot_all_metrics(self, histories: Dict[str, Dict], save_path=None):
        """
        绘制所有指标对比图
        
        Args:
            histories: 训练历史字典
            save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        metrics = ['accuracy', 'f1', 'loss']
        titles = ['Accuracy', 'F1 Score', 'Loss']
        
        for idx, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[idx]
            for algo_name, history in histories.items():
                if metric in history and 'rounds' in history:
                    ax.plot(history['rounds'], history[metric], 
                           marker='o', label=algo_name, linewidth=2, markersize=3)
            
            ax.set_xlabel('Round', fontsize=11)
            ax.set_ylabel(title, fontsize=11)
            ax.set_title(title, fontsize=12)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_path = os.path.join(self.figures_dir, 'all_metrics_comparison.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        print(f"Saved plot to {save_path}")
        plt.close()
    
    def create_comparison_table(self, results: Dict[str, Dict], 
                               save_path=None) -> pd.DataFrame:
        """
        创建对比表格
        
        Args:
            results: 结果字典 {algorithm_name: {'accuracy': [], 'f1': [], ...}}
            save_path: 保存路径
            
        Returns:
            DataFrame
        """
        data = []
        
        for algo_name, result in results.items():
            row = {
                'Algorithm': algo_name,
                'Final Accuracy': f"{result.get('final_accuracy', 0):.4f}",
                'Final F1': f"{result.get('final_f1', 0):.4f}",
                'Best Accuracy': f"{result.get('best_accuracy', 0):.4f}",
                'Best F1': f"{result.get('best_f1', 0):.4f}",
                'Convergence Round': result.get('convergence_round', 'N/A'),
                'Communication Cost (GB)': f"{result.get('comm_cost_gb', 0):.2f}",
            }
            data.append(row)
        
        df = pd.DataFrame(data)
        
        if save_path:
            df.to_csv(save_path, index=False)
            print(f"Saved table to {save_path}")
        else:
            save_path = os.path.join(self.tables_dir, 'comparison_table.csv')
            df.to_csv(save_path, index=False)
            print(f"Saved table to {save_path}")
        
        return df
    
    def plot_final_comparison(self, results: Dict[str, Dict], save_path=None):
        """
        绘制最终性能对比柱状图
        
        Args:
            results: 结果字典
            save_path: 保存路径
        """
        algorithms = list(results.keys())
        accuracies = [results[algo].get('final_accuracy', 0) for algo in algorithms]
        f1_scores = [results[algo].get('final_f1', 0) for algo in algorithms]
        
        x = np.arange(len(algorithms))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
        bars2 = ax.bar(x + width/2, f1_scores, width, label='F1 Score', alpha=0.8)
        
        ax.set_xlabel('Algorithm', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Final Performance Comparison', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(algorithms, rotation=15, ha='right')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_path = os.path.join(self.figures_dir, 'final_comparison.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        print(f"Saved plot to {save_path}")
        plt.close()
    
    def plot_communication_cost(self, results: Dict[str, Dict], save_path=None):
        """
        绘制通信开销对比图
        
        Args:
            results: 结果字典
            save_path: 保存路径
        """
        algorithms = list(results.keys())
        comm_costs = [results[algo].get('comm_cost_gb', 0) for algo in algorithms]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(algorithms, comm_costs, alpha=0.8, color='skyblue', edgecolor='navy')
        
        plt.xlabel('Algorithm', fontsize=12)
        plt.ylabel('Communication Cost (GB)', fontsize=12)
        plt.title('Communication Cost Comparison', fontsize=14)
        plt.xticks(rotation=15, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            plt.annotate(f'{height:.2f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_path = os.path.join(self.figures_dir, 'communication_cost.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        print(f"Saved plot to {save_path}")
        plt.close()
    
    def generate_report(self, experiment_name: str, results: Dict[str, Dict], 
                       histories: Dict[str, Dict]):
        """
        生成完整实验报告
        
        Args:
            experiment_name: 实验名称
            results: 结果字典
            histories: 训练历史字典
        """
        print(f"\n{'='*60}")
        print(f"Experiment Report: {experiment_name}")
        print(f"{'='*60}\n")
        
        # 创建表格
        df = self.create_comparison_table(results)
        print("\nComparison Table:")
        print(df.to_string(index=False))
        
        # 绘制图表
        self.plot_all_metrics(histories)
        self.plot_final_comparison(results)
        self.plot_communication_cost(results)
        
        # 绘制各算法的训练曲线
        for metric in ['accuracy', 'f1', 'loss']:
            save_path = os.path.join(self.figures_dir, f'{experiment_name}_{metric}_curve.png')
            self.plot_training_curves(histories, metric=metric, save_path=save_path,
                                     title=f'{experiment_name} - {metric.capitalize()}')
        
        print(f"\n{'='*60}")
        print(f"Report saved to {self.results_dir}")
        print(f"{'='*60}\n")
