#!/usr/bin/env python3
"""Тестовый скрипт для отладки NeMo конфигурации с model_utils"""

from omegaconf import OmegaConf
from nemo.utils import model_utils

# Создаем простую конфигурацию
config = {
    "device": "cpu",
    "diarizer": {
        "manifest_filepath": "/tmp/test.json",
        "out_dir": "/tmp/output",
    }
}

print("1. Исходная конфигурация:")
cfg = OmegaConf.create(config)
print(f"   device в cfg: {'device' in cfg}")
print(f"   cfg.keys(): {list(cfg.keys())}")

print("\n2. После convert_model_config_to_dict_config:")
cfg2 = model_utils.convert_model_config_to_dict_config(cfg)
print(f"   device в cfg2: {'device' in cfg2}")
print(f"   cfg2.keys(): {list(cfg2.keys())}")
if 'device' in cfg2:
    print(f"   cfg2.device = {cfg2.device}")

print("\n3. После maybe_update_config_version:")
cfg3 = model_utils.maybe_update_config_version(cfg2)
print(f"   device в cfg3: {'device' in cfg3}")
print(f"   cfg3.keys(): {list(cfg3.keys())}")
print(f"   struct mode: {OmegaConf.is_struct(cfg3)}")
if 'device' in cfg3:
    print(f"   cfg3.device = {cfg3.device}")

print("\n4. Пробуем прочитать device из cfg3:")
try:
    device = cfg3.device
    print(f"   Успешно: cfg3.device = {device}")
except Exception as e:
    print(f"   Ошибка: {type(e).__name__}: {e}")
