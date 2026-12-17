"""
评估指标计算
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import confusion_matrix, classification_report


class MetricsCalculator:
    """评估指标计算器"""
    
    @staticmethod
    def calculate_accuracy(predictions, targets):
        """计算准确率"""
        return accuracy_score(targets, predictions)
    
    @staticmethod
    def calculate_f1(predictions, targets, average='weighted'):
        """计算F1分数"""
        return f1_score(targets, predictions, average=average, zero_division=0)
    
    @staticmethod
    def calculate_precision(predictions, targets, average='weighted'):
        """计算精确率"""
        return precision_score(targets, predictions, average=average, zero_division=0)
    
    @staticmethod
    def calculate_recall(predictions, targets, average='weighted'):
        """计算召回率"""
        return recall_score(targets, predictions, average=average, zero_division=0)
    
    @staticmethod
    def calculate_confusion_matrix(predictions, targets):
        """计算混淆矩阵"""
        return confusion_matrix(targets, predictions)
    
    @staticmethod
    def calculate_all_metrics(predictions, targets):
        """计算所有指标"""
        return {
            'accuracy': MetricsCalculator.calculate_accuracy(predictions, targets),
            'f1': MetricsCalculator.calculate_f1(predictions, targets),
            'precision': MetricsCalculator.calculate_precision(predictions, targets),
            'recall': MetricsCalculator.calculate_recall(predictions, targets),
        }
    
    @staticmethod
    def calculate_convergence_round(history, threshold=0.95, window=5):
        """
        计算收敛轮数
        
        Args:
            history: 训练历史 {'rounds': [], 'accuracy': [], ...}
            threshold: 收敛阈值（达到最大性能的百分比）
            window: 滑动窗口大小
            
        Returns:
            收敛轮数
        """
        if not history or 'accuracy' not in history or not history['accuracy']:
            return -1
        
        accuracies = history['accuracy']
        max_acc = max(accuracies)
        target_acc = max_acc * threshold
        
        # 找到连续window轮都超过target_acc的点
        for i in range(len(accuracies) - window + 1):
            if all(acc >= target_acc for acc in accuracies[i:i+window]):
                return history['rounds'][i] if 'rounds' in history else i
        
        return -1
    
    @staticmethod
    def calculate_communication_cost(algorithm_type, num_clients, num_rounds, model_size_mb=1.0):
        """
        计算通信开销
        
        Args:
            algorithm_type: 算法类型 ('fl', 'sl', 'hfl', 'stsl')
            num_clients: 客户端数量
            num_rounds: 训练轮数
            model_size_mb: 模型大小（MB）
            
        Returns:
            通信开销（MB）
        """
        if algorithm_type == 'fl':
            # FL: 2n per round (upload + download)
            transmissions = 2 * num_clients * num_rounds
        elif algorithm_type == 'sl':
            # SL: n(n+1) per round (all-to-all P2P)
            transmissions = num_clients * (num_clients + 1) * num_rounds
        elif algorithm_type == 'hfl':
            # HFL: 4n per round (client->edge->cloud->edge->client)
            transmissions = 4 * num_clients * num_rounds
        elif algorithm_type == 'stsl':
            # ST-SL: 类似HFL但有额外CTME开销
            transmissions = 4 * num_clients * num_rounds * 1.2
        else:
            transmissions = 0
        
        return transmissions * model_size_mb
