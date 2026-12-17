"""
数据生成配置
"""


class DataConfig:
    """数据配置类"""
    
    # 特征类型定义
    FEATURE_TYPES = {
        'high_activity_short': {
            'name': '高活动短占用',
            'activity_rate': 0.8,  # 高活动率
            'occupancy_duration': 0.3,  # 短占用时长
            'lambda_freq': 5.0,  # 高泊松参数
            'scale_time': 2.0,  # 短指数分布scale
        },
        'high_activity_long': {
            'name': '高活动长占用',
            'activity_rate': 0.8,
            'occupancy_duration': 0.7,
            'lambda_freq': 5.0,
            'scale_time': 8.0,
        },
        'low_activity_short': {
            'name': '低活动短占用',
            'activity_rate': 0.3,
            'occupancy_duration': 0.3,
            'lambda_freq': 1.0,
            'scale_time': 2.0,
        },
        'low_activity_long': {
            'name': '低活动长占用',
            'activity_rate': 0.3,
            'occupancy_duration': 0.7,
            'lambda_freq': 1.0,
            'scale_time': 8.0,
        },
    }
    
    # 社区配置 (Section 3.3.1)
    COMMUNITY_CONFIG = {
        'community_a': {
            'feature_type': 'high_activity_short',
            'num_clients': 25,
            'location': 'dense_area_1',
        },
        'community_b': {
            'feature_type': 'low_activity_long',
            'num_clients': 25,
            'location': 'dense_area_2',
        },
    }
    
    # 数据生成参数
    SAMPLES_PER_CLIENT = 500
    TRAIN_RATIO = 0.8
    
    # 时间窗口
    TIME_WINDOW_HOURS = 24
    FREQ_BINS = 10
    
    # 跨周期实验配置 (Section 3.3.2)
    CROSS_PERIOD_CONFIG = {
        'period_a_hours': 1,
        'period_b_hours': 1,
        'feature_a': 'high_activity_short',
        'feature_b': 'low_activity_long',
        'switch_interval': 50,  # 轮数切换点
    }
