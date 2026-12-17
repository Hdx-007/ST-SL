"""
实验配置基类
"""
import torch


class ExperimentConfig:
    """实验配置类"""
    
    # 设备配置
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 实验规模
    NUM_CLIENTS = 50
    NUM_ROUNDS = 30
    LOCAL_EPOCHS = 2

    # ===== 团队定稿口径 =====
    # 三个随机种子，结果报 mean±std；每个种子独立进程、独立数据快照
    SEEDS = (42, 43, 44)
    # 每个 client 训练集按时间切最后 20% 作 validation，test 只在最终评估一次
    VAL_RATIO = 0.2
    # 每客户端每轮最大 batch 数；None 表示完整 epoch
    MAX_BATCHES_PER_CLIENT = None
    # 每两轮、每方向 1 个 client 迁移
    MIGRATION_INTERVAL = 2
    MIGRATIONS_PER_DIRECTION = 1
    # 收敛：F1>=0.5 连续 5 轮且方差<0.01
    CONVERGENCE_MIN_F1 = 0.5
    CONVERGENCE_WINDOW = 5
    CONVERGENCE_VAR_THRESHOLD = 0.01
    # 统一模型（CPU 跑不动时可改为 CNN2DSmall）
    DEFAULT_MODEL = 'CNN2DSmall'
    # ST-SL 通信量公式 m(n+2)+2 中的 m（跨层聚合代表数，取根节点分支数）
    STSL_REPRESENTATIVES = 3
    
    # 学习参数
    LEARNING_RATE = 0.01
    BATCH_SIZE = 32
    MOMENTUM = 0.9
    WEIGHT_DECAY = 1e-4
    
    # 模型参数
    INPUT_CHANNELS = 1
    NUM_CLASSES = 2  # 二分类: 占用/空闲
    
    # 数据参数
    INPUT_HEIGHT = 24
    INPUT_WIDTH = 10
    
    # ST-SL特定参数
    TREE_BRANCH_FACTOR = 3
    TREE_DEPTH = 4
    CTME_INTERVAL = 5
    SIMILARITY_THRESHOLD = 0.8
    FUSION_RATIO = 0.5
    
    # HFL参数
    NUM_EDGE_SERVERS = 5
    
    # 随机种子
    RANDOM_SEED = 42
    
    # 评估参数
    EVAL_INTERVAL = 1
    
    @classmethod
    def to_dict(cls):
        """转换为字典"""
        return {
            'device': str(cls.DEVICE),
            'num_clients': cls.NUM_CLIENTS,
            'num_rounds': cls.NUM_ROUNDS,
            'local_epochs': cls.LOCAL_EPOCHS,
            'learning_rate': cls.LEARNING_RATE,
            'batch_size': cls.BATCH_SIZE,
            'input_height': cls.INPUT_HEIGHT,
            'input_width': cls.INPUT_WIDTH,
            'num_classes': cls.NUM_CLASSES,
            'tree_branch_factor': cls.TREE_BRANCH_FACTOR,
            'tree_depth': cls.TREE_DEPTH,
            'ctme_interval': cls.CTME_INTERVAL,
            'similarity_threshold': cls.SIMILARITY_THRESHOLD,
            'seeds': list(cls.SEEDS),
            'val_ratio': cls.VAL_RATIO,
            'max_batches_per_client': cls.MAX_BATCHES_PER_CLIENT,
            'migration_interval': cls.MIGRATION_INTERVAL,
            'migrations_per_direction': cls.MIGRATIONS_PER_DIRECTION,
            'convergence_min_f1': cls.CONVERGENCE_MIN_F1,
            'convergence_window': cls.CONVERGENCE_WINDOW,
            'convergence_var_threshold': cls.CONVERGENCE_VAR_THRESHOLD,
            'default_model': cls.DEFAULT_MODEL,
            'stsl_representatives': cls.STSL_REPRESENTATIVES,
        }
