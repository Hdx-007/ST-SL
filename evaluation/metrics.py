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
        """计算收敛轮数（保留用于旧结果分析）"""
        if not history or 'accuracy' not in history or not history['accuracy']:
            return -1

        accuracies = history['accuracy']
        max_acc = max(accuracies)
        target_acc = max_acc * threshold

        for i in range(len(accuracies) - window + 1):
            if all(acc >= target_acc for acc in accuracies[i:i + window]):
                return history['rounds'][i] if 'rounds' in history else i

        return -1

    @staticmethod
    def calculate_communication_cost(algorithm_type, num_clients, num_rounds,
                                     model_size_mb, num_representatives=3):
        """
        计算通信开销

        口径（每轮消息数）：
        - FL: 2n
        - SL: n(n+1)
        - HFL: 4n
        - ST-SL: m(n+2)+2（论文 Section 3.3.1 公式，m 为跨层聚合代表数）

        模型大小取实际参数字节数，不再硬编码 1 MB。

        Returns:
            通信开销（MB）
        """
        if algorithm_type == 'fl':
            transmissions_per_round = 2 * num_clients
        elif algorithm_type == 'sl':
            transmissions_per_round = num_clients * (num_clients + 1)
        elif algorithm_type == 'hfl':
            transmissions_per_round = 4 * num_clients
        elif algorithm_type == 'stsl':
            transmissions_per_round = num_representatives * (num_clients + 2) + 2
        else:
            transmissions_per_round = 0

        return transmissions_per_round * num_rounds * model_size_mb
