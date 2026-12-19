#!/usr/bin/env python3
"""Тестовый скрипт для отладки ClusteringDiarizer инициализации"""

from omegaconf import OmegaConf

# Создаем полную конфигурацию как в nemo_diarization_addon.py
config = {
    "device": "cpu",
    "diarizer": {
        "manifest_filepath": "/tmp/test.json",
        "out_dir": "/tmp/output",
        "oracle_vad": False,  # ВКЛЮЧАЕМ VAD чтобы воспроизвести ошибку
        "vad": {
            "model_path": "vad_multilingual_marblenet",
            "parameters": {
                "onset": 0.5,
                "offset": 0.5,
            }
        },
        "clustering": {
            "parameters": {
                "oracle_num_speakers": False,
                "max_num_speakers": 8,
            }
        },
        "speaker_embeddings": {
            "model_path": "titanet_large",
            "parameters": {
                "window_length_in_sec": 1.5,
                "shift_length_in_sec": 0.75,
            }
        },
    }
}

print("1. Исходная конфигурация (dict):")
print(f"   device в config: {'device' in config}")

print("\n2. Создаем OmegaConf:")
cfg = OmegaConf.create(config)
print(f"   device в cfg: {'device' in cfg}")
print(f"   cfg.device = {cfg.device}")

print("\n3. Отключаем struct mode:")
OmegaConf.set_struct(cfg, False)

print("\n4. Пытаемся создать ClusteringDiarizer:")
try:
    from nemo.collections.asr.models import ClusteringDiarizer
    model = ClusteringDiarizer(cfg=cfg)
    print(f"   Успешно создан! model._cfg.device = {model._cfg.device}")
except Exception as e:
    print(f"   Ошибка: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
