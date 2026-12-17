"""
模型基类
"""
import torch
import torch.nn as nn


class BaseModel(nn.Module):
    """模型基类"""
    
    def __init__(self):
        super(BaseModel, self).__init__()
        
    def get_parameters(self):
        """获取模型参数"""
        return {name: param.clone().detach() for name, param in self.named_parameters()}
    
    def set_parameters(self, params):
        """设置模型参数"""
        for name, param in self.named_parameters():
            if name in params:
                param.data.copy_(params[name])
    
    def count_parameters(self):
        """计算模型参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
