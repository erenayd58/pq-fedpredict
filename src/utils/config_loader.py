# src/utils/config_loader.py
import os
import random
from dataclasses import dataclass

import numpy as np
import yaml


@dataclass
class Cfg:
    project: dict
    data: dict
    preprocess: dict
    model: dict
    train: dict


def load_cfg(path="config/config.yaml") -> Cfg:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Cfg(**raw)


def set_seed(seed: int):
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_mlflow(uri: str):
    import mlflow

    os.makedirs(uri, exist_ok=True)
    mlflow.set_tracking_uri(uri)
