#!/usr/bin/env python3
"""Тестовый скрипт для отладки NeMo конфигурации"""

from omegaconf import OmegaConf

# Создаем простую конфигурацию
config = {
    "device": "cpu",
    "diarizer": {
        "manifest_filepath": "/tmp/test.json",
        "out_dir": "/tmp/output",
    }
}

print("1. Создаем OmegaConf из dict:")
cfg = OmegaConf.create(config)
print(f"   device в cfg: {'device' in cfg}")
print(f"   cfg.keys(): {list(cfg.keys())}")
if 'device' in cfg:
    print(f"   cfg.device = {cfg.device}")

print("\n2. Включаем struct mode:")
OmegaConf.set_struct(cfg, True)
print(f"   struct mode: {OmegaConf.is_struct(cfg)}")

print("\n3. Пробуем прочитать device:")
try:
    device = cfg.device
    print(f"   Успешно: cfg.device = {device}")
except Exception as e:
    print(f"   Ошибка: {e}")

print("\n4. Пробуем прочитать diarizer.manifest_filepath:")
try:
    manifest = cfg.diarizer.manifest_filepath
    print(f"   Успешно: cfg.diarizer.manifest_filepath = {manifest}")
except Exception as e:
    print(f"   Ошибка: {e}")
