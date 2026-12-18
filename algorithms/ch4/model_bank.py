"""第四章 pilot：最小的事件驱动模型池（ModelBank）。"""
import copy
from typing import Dict, List, Optional

import torch


class ModelBank:
    """按 regime/region 保存模型状态与元数据，检索只依据验证集分数。"""

    def __init__(self, model_class, model_config, device='cpu'):
        self.model_class = model_class
        self.model_config = model_config
        self.device = device
        self.entries: Dict[str, Dict] = {}

    def add(self, key: str, model: torch.nn.Module, metadata: Dict):
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.entries[key] = {'state': state, 'metadata': dict(metadata)}

    def has(self, key: str) -> bool:
        return key in self.entries

    def get_state(self, key: str) -> Dict:
        return self.entries[key]['state']

    def load_into(self, key: str, model: torch.nn.Module):
        model.load_state_dict(copy.deepcopy(self.entries[key]['state']))
        return model

    def new_model(self):
        return self.model_class(**self.model_config).to(self.device)

    def metadata(self) -> List[Dict]:
        return [dict(entry['metadata']) for entry in self.entries.values()]

    def candidates(self, event_type: str, region: str) -> List[str]:
        keys = []
        for key, entry in self.entries.items():
            meta = entry['metadata']
            if meta.get('event_type') != event_type:
                continue
            if meta.get('region') in (region, 'all'):
                keys.append(key)
        return keys
