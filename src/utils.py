from __future__ import annotations
import json, os, random
from pathlib import Path
import numpy as np
import torch


def set_seed(seed: int = 2048) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path) -> Path:
    p = Path(path); p.mkdir(parents=True, exist_ok=True); return p


def save_json(obj, path) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8') as f: json.dump(obj, f, ensure_ascii=False, indent=2)


def to_device(batch, device):
    if isinstance(batch, (list, tuple)):
        return type(batch)(to_device(x, device) for x in batch)
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    return batch.to(device) if hasattr(batch, 'to') else batch


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
