"""
CNN2D本地模型实现
根据论文Table 2，CNN2D是性能最佳的本地模型

时序预测版本：支持60秒时间窗口
SC2数据集版本：支持input_width=20 (snr, mcs, centerFreq, bandwidth, psd x 16)

输入形状支持:
- 合成数据: (batch_size, 1, 60, 10)
- SC2数据:   (batch_size, 1, 60, 20)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_model import BaseModel


class CNN2D(BaseModel):
    """
    CNN2D模型架构

    输入: 2D频谱数据 (batch_size, channels, 60, 10)
    结构:
        - 3层卷积层 (32, 64, 128 filters)
        - 全连接层: 256 -> num_classes
        - 激活函数: ReLU
        - 正则化: BatchNorm + Dropout(0.5)
    """

    def __init__(self, input_channels=1, num_classes=2, input_height=60, input_width=10, dropout=0.5):
        super(CNN2D, self).__init__()

        self.input_channels = input_channels
        self.num_classes = num_classes
        self.input_height = input_height
        self.input_width = input_width

        # 卷积层 1: 输入 -> 32 filters
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 卷积层 2: 32 -> 64 filters
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 卷积层 3: 64 -> 128 filters
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 计算全连接层输入大小
        # 经过3次pooling后: height = 60/8 = 7, width = 10/8 = 1 (向下取整)
        self.fc_input_height = input_height // 8
        self.fc_input_width = input_width // 8
        fc_input_size = 128 * self.fc_input_height * self.fc_input_width

        # 全连接层
        self.fc1 = nn.Linear(fc_input_size, 256)
        self.fc_bn = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        """前向传播"""
        # 卷积层 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)

        # 卷积层 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)

        # 卷积层 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool3(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = self.fc1(x)
        x = self.fc_bn(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

    def get_feature_maps(self, x):
        """获取特征图（用于可视化）"""
        features = []

        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        features.append(x.clone())
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        features.append(x.clone())
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        features.append(x.clone())

        return features


class CNN2DSmall(BaseModel):
    """轻量级CNN2D变体（用于资源受限设备）"""

    def __init__(self, input_channels=1, num_classes=2, input_height=60, input_width=10, dropout=0.3):
        super(CNN2DSmall, self).__init__()

        self.input_height = input_height
        self.input_width = input_width

        self.conv1 = nn.Conv2d(input_channels, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 计算全连接层输入大小
        fc_input_height = input_height // 4
        fc_input_width = input_width // 4
        self.fc1 = nn.Linear(32 * fc_input_height * fc_input_width, 128)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
