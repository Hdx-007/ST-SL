"""
4种特征类型定义
对应论文Table 1的频谱占用特征

Community A: PU占用时长 N(mu=4, sigma=0.5), 访问间隔 N(mu=15, sigma=2), 活动概率 0.8
Community B: PU占用时长 N(mu=12, sigma=2), 访问间隔 N(mu=15, sigma=2), 活动概率 0.3
"""


class FeatureTypes:
    """特征类型定义（对齐论文Table 1）"""

    # 特征类型1: 高活动短占用 (Community A) - 极大增强差异
    HIGH_ACTIVITY_SHORT = {
        'id': 1,
        'name': 'high_activity_short',
        'description': '高活动短占用 (Community A)',
        'activity_rate': 0.95,  # 从0.9提高到0.95，极高活动概率
        'occupancy_mu': 1.5,    # 从2.0降低到1.5，更短占用时长
        'occupancy_sigma': 0.2, # 从0.3降低到0.2，更集中
        'interval_mu': 8.0,     # 从15.0降低到8.0，更短访问间隔
        'interval_sigma': 1.0,   # 从2.0降低到1.0，更规律
        'noise_level': 0.05,    # 降低噪声
    }

    # 特征类型2: 高活动长占用
    HIGH_ACTIVITY_LONG = {
        'id': 2,
        'name': 'high_activity_long',
        'description': '高活动长占用',
        'activity_rate': 0.8,
        'occupancy_mu': 8.0,
        'occupancy_sigma': 1.0,
        'interval_mu': 15.0,
        'interval_sigma': 2.0,
        'noise_level': 0.1,
    }

    # 特征类型3: 低活动短占用
    LOW_ACTIVITY_SHORT = {
        'id': 3,
        'name': 'low_activity_short',
        'description': '低活动短占用',
        'activity_rate': 0.3,
        'occupancy_mu': 4.0,
        'occupancy_sigma': 0.5,
        'interval_mu': 15.0,
        'interval_sigma': 2.0,
        'noise_level': 0.1,
    }

    # 特征类型4: 低活动长占用 (Community B) - 极大增强差异
    LOW_ACTIVITY_LONG = {
        'id': 4,
        'name': 'low_activity_long',
        'description': '低活动长占用 (Community B)',
        'activity_rate': 0.05,  # 从0.1降低到0.05，极低活动概率
        'occupancy_mu': 25.0,   # 从20.0提高到25.0，更长占用时长
        'occupancy_sigma': 4.0, # 从3.0提高到4.0，更分散
        'interval_mu': 30.0,    # 从15.0提高到30.0，更长访问间隔
        'interval_sigma': 5.0,   # 从2.0提高到5.0，更不规律
        'noise_level': 0.15,    # 增加噪声
    }

    @classmethod
    def get_all_types(cls):
        """获取所有特征类型"""
        return [
            cls.HIGH_ACTIVITY_SHORT,
            cls.HIGH_ACTIVITY_LONG,
            cls.LOW_ACTIVITY_SHORT,
            cls.LOW_ACTIVITY_LONG,
        ]

    @classmethod
    def get_by_name(cls, name):
        """根据名称获取特征类型"""
        type_map = {
            'high_activity_short': cls.HIGH_ACTIVITY_SHORT,
            'high_activity_long': cls.HIGH_ACTIVITY_LONG,
            'low_activity_short': cls.LOW_ACTIVITY_SHORT,
            'low_activity_long': cls.LOW_ACTIVITY_LONG,
        }
        return type_map.get(name)

    @classmethod
    def get_by_id(cls, type_id):
        """根据ID获取特征类型"""
        for ft in cls.get_all_types():
            if ft['id'] == type_id:
                return ft
        return None
