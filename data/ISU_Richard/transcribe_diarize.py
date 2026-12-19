#!/usr/bin/env python3
"""
Локальный пайплайн транскрибации и диаризации.

Пайплайн:
1. Препроцессинг (AudioPreprocessor): конвертация в WAV 16kHz, шумоподавление, нормализация
2. Разбивка на чанки по 25-30 сек по падению амплитуды (AudioChunker)
3. Транскрибация каждого чанка через whisperX (faster-whisper) + forced alignment
   -> точные таймкоды по словам, чанки склеиваются в общую временную шкалу
4. Диаризация через pyannote.audio (внутри whisperX) — на всей записи целиком
   (диаризацию нельзя делать по чанкам отдельно: кластеризация спикеров должна
   видеть всю запись, иначе один и тот же человек в разных чанках может
   получить разные номера)
5. Сопоставление сегментов/слов со спикерами
6. Сохранение в .txt и .json

Всё работает локально. Модели скачиваются один раз при первом запуске
и кэшируются в ~/.cache — дальше работает офлайн.

Установка:
    pip install numpy scipy whisperx
    pip install noisereduce   # опционально, для шумоподавления

Токен для диаризации: см. инструкцию в конце файла или README сообщения.

Использование:
    python transcribe_diarize_local.py audio.wav
    python transcribe_diarize_local.py audio.wav --denoise --num-speakers 2
    python transcribe_diarize_local.py audio.wav --model large-v3 --device cuda
    python transcribe_diarize_local.py audio.wav --no-diarize
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
from scipy.io import wavfile

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False

try:
    import whisperx
except ImportError:
    print("❌ whisperx не установлен. Установите: pip install whisperx")
    sys.exit(1)

# Отключение SSL verification для корпоративной сети
import ssl
import urllib3
import requests
from functools import partialmethod

ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Патч requests для отключения verify
original_request = requests.Session.request
def patched_request(self, *args, **kwargs):
    kwargs['verify'] = False
    return original_request(self, *args, **kwargs)
requests.Session.request = patched_request

def load_audio_no_ffmpeg(path: str) -> np.ndarray:
    """Замена whisperx.load_audio() без системного ffmpeg — только для WAV 16kHz mono"""
    sr, audio = wavfile.read(path)
    if sr != 16000:
        raise ValueError(f"Ожидается 16kHz, получено {sr}Hz")
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    return audio

# ---------------------------------------------------------------------------
# Шаг 1: Препроцессинг
# ---------------------------------------------------------------------------

class AudioPreprocessor:
    """Препроцессинг аудио: конвертация в WAV 16kHz, шумоподавление, нормализация"""

    def __init__(self, enable_denoise: bool = False, denoise_strength: float = 0.5):
        self.enable_denoise = enable_denoise
        self.denoise_strength = denoise_strength

    def resample_to_16khz(self, audio: np.ndarray, original_sr: int) -> np.ndarray:
        if original_sr == 16000:
            return audio
        print(f"Ресемплинг {original_sr}Hz → 16000Hz...")
        from scipy import signal
        num_samples = int(len(audio) * 16000 / original_sr)
        resampled = signal.resample(audio, num_samples)
        return resampled.astype(np.int16)

    def normalize_volume(self, audio: np.ndarray) -> np.ndarray:
        audio_float = audio.astype(np.float32)
        max_val = np.abs(audio_float).max()
        if max_val > 0:
            audio_float = audio_float / max_val * 32767 * 0.9
        return audio_float.astype(np.int16)

    def reduce_noise(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if not NOISEREDUCE_AVAILABLE:
            print("⚠️  noisereduce не установлен, пропускаем")
            return audio
        print("🔇 Шумоподавление...")
        reduced = nr.reduce_noise(
            y=audio.astype(np.float32),
            sr=sample_rate,
            stationary=True,
            prop_decrease=self.denoise_strength,
        )
        return reduced.astype(np.int16)

    def preprocess(self, input_path: str, output_path: str) -> str:
        print("=" * 70)
        print("📋 ПРЕПРОЦЕССИНГ АУДИО")
        print("=" * 70)

        audio, sr = self.load_audio(input_path)
        print(f"✓ Загружено: {len(audio)/sr:.1f}s, {sr}Hz")

        audio = self.resample_to_16khz(audio, sr)
        sr = 16000

        if self.enable_denoise:
            audio = self.reduce_noise(audio, sr)

        audio = self.normalize_volume(audio)
        print("✓ Громкость нормализована")

        wavfile.write(output_path, sr, audio)
        print(f"✓ Сохранено: {output_path}")

        return output_path


# ---------------------------------------------------------------------------
# Шаг 2: Чанкинг
# ---------------------------------------------------------------------------

class AudioChunker:
    """Разбивка аудио на чанки по падению амплитуды (25-30 сек)"""

    def __init__(
            self,
            target_duration: int = 30,
            silence_thresh_percentile: int = 20,
            min_silence_len: float = 0.5,
    ):
        self.target_duration = target_duration
        self.silence_thresh_percentile = silence_thresh_percentile
        self.min_silence_len = min_silence_len

    def find_silence_moments(self, audio: np.ndarray, sample_rate: int) -> List[dict]:
        window_size = int(0.1 * sample_rate)
        rms = np.array([
            np.sqrt(np.mean(audio[i:i + window_size].astype(np.float64) ** 2))
            for i in range(0, len(audio) - window_size, window_size // 2)
        ])

        silence_threshold = np.percentile(rms, self.silence_thresh_percentile)
        is_silent = rms < silence_threshold

        silences = []
        in_silence = False
        silence_start = 0
        samples_per_window = window_size // 2
        min_silence_samples = int(self.min_silence_len * sample_rate / samples_per_window)

        for i, silent in enumerate(is_silent):
            if silent and not in_silence:
                silence_start = i
                in_silence = True
            elif not silent and in_silence:
                silence_duration = i - silence_start
                if silence_duration >= min_silence_samples:
                    start_ms = int(silence_start * samples_per_window / sample_rate * 1000)
                    end_ms = int(i * samples_per_window / sample_rate * 1000)
                    silences.append({'start': start_ms, 'end': end_ms})
                in_silence = False

        return silences

    def find_split_points(self, silences: List[dict], duration_ms: int) -> List[int]:
        target_ms = self.target_duration * 1000
        min_chunk_ms = int(self.target_duration * 500)  # 50% от target = минимум
        max_chunk_ms = int(self.target_duration * 1500)  # 150% от target = максимум

        if not silences:
            return list(range(0, duration_ms, target_ms)) + [duration_ms]

        split_points = [0]
        current_pos = 0

        while current_pos < duration_ms:
            target_pos = current_pos + target_ms
            if target_pos >= duration_ms:
                break

            best_split = None
            min_distance = float('inf')
            for silence in silences:
                silence_middle = (silence['start'] + silence['end']) // 2
                # Проверяем, что чанк будет в пределах [min, max]
                chunk_duration = silence_middle - current_pos
                if min_chunk_ms <= chunk_duration <= max_chunk_ms:
                    if silence['start'] > current_pos:
                        distance = abs(silence_middle - target_pos)
                        if distance < min_distance:
                            min_distance = distance
                            best_split = silence_middle

            if best_split:
                split_points.append(best_split)
                current_pos = best_split
            else:
                # Если не нашли подходящую тишину, режем точно по target
                split_points.append(target_pos)
                current_pos = target_pos

        split_points.append(duration_ms)
        return split_points

    def create_chunks(self, audio_path: str, output_dir: str) -> List[Dict]:
        """Создаёт wav-файлы чанков, возвращает список {path, offset_ms}"""
        print("\n" + "=" * 70)
        print("✂️  РАЗБИВКА НА ЧАНКИ")
        print("=" * 70)

        sr, audio = wavfile.read(audio_path)
        duration_ms = int(len(audio) / sr * 1000)

        silences = self.find_silence_moments(audio, sr)
        split_points = self.find_split_points(silences, duration_ms)

        chunks_dir = os.path.join(output_dir, "chunks")
        os.makedirs(chunks_dir, exist_ok=True)

        chunks = []
        for i in range(len(split_points) - 1):
            start_ms, end_ms = split_points[i], split_points[i + 1]
            duration_s = (end_ms - start_ms) / 1000
            start_sample = int(start_ms / 1000 * sr)
            end_sample = int(end_ms / 1000 * sr)
            chunk_audio = audio[start_sample:end_sample]

            chunk_path = os.path.join(chunks_dir, f"chunk_{i:04d}.wav")
            wavfile.write(chunk_path, sr, chunk_audio)
            chunks.append({"path": chunk_path, "offset_ms": start_ms})
            print(f"  Чанк {i+1}: {duration_s:.1f}с")

        print(f"✓ Создано чанков: {len(chunks)}")
        return chunks


# ---------------------------------------------------------------------------
# Шаг 3: Транскрибация чанков через whisperX + alignment
# ---------------------------------------------------------------------------

def transcribe_chunks(chunks: List[Dict], model_size: str, device: str,
                      compute_type: str, language: str, batch_size: int) -> Tuple[List[Dict], str]:
    print("\n" + "=" * 70)
    print("🗣️  ТРАНСКРИБАЦИЯ ЧАНКОВ (whisperX)")
    print("=" * 70)

    # Отключение SSL verification для корпоративной сети
    os.environ['CURL_CA_BUNDLE'] = ''
    os.environ['REQUESTS_CA_BUNDLE'] = ''

    model = whisperx.load_model(
        model_size, device=device, compute_type=compute_type,
        language=language if language != "auto" else None,
    )

    detected_language = language
    all_segments = []

    align_model, align_metadata, align_lang = None, None, None

    for i, chunk in enumerate(chunks):
        print(f"  [{i+1}/{len(chunks)}] {chunk['path']}")
        audio = load_audio_no_ffmpeg(chunk["path"])
        result = model.transcribe(audio, batch_size=batch_size)
        detected_language = result.get("language", detected_language)

        if not result["segments"]:
            continue

        if align_model is None or align_lang != detected_language:
            if align_model is not None:
                del align_model
            align_model, align_metadata = whisperx.load_align_model(
                language_code=detected_language, device=device
            )
            align_lang = detected_language

        aligned = whisperx.align(
            result["segments"], align_model, align_metadata, audio, device,
            return_char_alignments=False,
        )

        offset_s = chunk["offset_ms"] / 1000
        for seg in aligned["segments"]:
            seg["start"] = seg.get("start", 0) + offset_s
            seg["end"] = seg.get("end", 0) + offset_s
            for w in seg.get("words", []):
                if "start" in w:
                    w["start"] += offset_s
                if "end" in w:
                    w["end"] += offset_s
            all_segments.append(seg)

    del model
    if align_model is not None:
        del align_model

    print(f"✓ Транскрибировано сегментов: {len(all_segments)}")
    return all_segments, detected_language


# ---------------------------------------------------------------------------
# Шаг 4-5: Диаризация на полной записи + сопоставление со спикерами
# ---------------------------------------------------------------------------

def diarize_full_audio(audio_path: str, segments: List[Dict], device: str,
                       hf_token: str, num_speakers=None, min_speakers=None,
                       max_speakers=None) -> List[Dict]:
    print("\n" + "=" * 70)
    print("🎙️  ДИАРИЗАЦИЯ (на всей записи целиком)")
    print("=" * 70)

    diarize_model = whisperx.diarize.DiarizationPipeline(
        token=hf_token, device=device
    )
    audio = load_audio_no_ffmpeg(audio_path)
    diarize_segments = diarize_model(
        audio, num_speakers=num_speakers,
        min_speakers=min_speakers, max_speakers=max_speakers,
    )

    result = whisperx.assign_word_speakers(diarize_segments, {"segments": segments})
    speakers = {seg.get("speaker", "UNKNOWN") for seg in result["segments"]}
    print(f"✓ Найдено спикеров: {len(speakers)}")

    return result["segments"]


# ---------------------------------------------------------------------------
# Шаг 6: Сохранение
# ---------------------------------------------------------------------------

def format_time(seconds: float) -> str:
    if seconds is None:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def save_txt(segments: List[Dict], output_path: str):
    with open(output_path, "w", encoding="utf-8") as f:
        current_speaker = None
        for seg in segments:
            speaker = seg.get("speaker", "SPEAKER_00")
            if speaker != current_speaker:
                f.write(f"\n[{speaker}]\n")
                current_speaker = speaker
            f.write(f"{format_time(seg.get('start'))} | {seg['text'].strip()}\n")
    print(f"✓ Текст: {output_path}")


def save_json(segments: List[Dict], output_path: str):
    out = []
    for seg in segments:
        item = {
            "start": seg.get("start"),
            "end": seg.get("end"),
            "speaker": seg.get("speaker", "SPEAKER_00"),
            "text": seg["text"].strip(),
        }
        if seg.get("words"):
            item["words"] = [
                {
                    "word": w.get("word"),
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "speaker": w.get("speaker"),
                }
                for w in seg["words"]
            ]
        out.append(item)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"✓ JSON: {output_path}")


def print_preview(segments: List[Dict], max_lines: int = 15):
    print("\n" + "=" * 70)
    print("📄 ПРЕВЬЮ")
    print("=" * 70)
    current_speaker = None
    count = 0
    for seg in segments:
        speaker = seg.get("speaker", "SPEAKER_00")
        if speaker != current_speaker:
            print(f"\n[{speaker}]")
            current_speaker = speaker
        print(f"{format_time(seg.get('start'))} | {seg['text'].strip()}")
        count += 1
        if count >= max_lines:
            print("\n... (см. полный вывод в файлах)")
            return


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():

    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context
    os.environ['CURL_CA_BUNDLE'] = ''
    os.environ['REQUESTS_CA_BUNDLE'] = ''

    parser = argparse.ArgumentParser(
        description="Локальный пайплайн: препроцессинг + чанкинг + whisperX + диаризация",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", help="Входной аудио файл")
    parser.add_argument("--denoise", action="store_true", help="Включить шумоподавление")
    parser.add_argument("--denoise-strength", type=float, default=0.9)
    parser.add_argument("--chunk-duration", type=int, default=10)
    parser.add_argument("--model", default="base",
                        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--language", default="ru")
    parser.add_argument("--no-diarize", action="store_true")
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--hf-token", default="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")
    parser.add_argument("--output-dir", default="output")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"❌ Файл не найден: {args.input}")
        return 1

    if not args.no_diarize and not args.hf_token:
        print("❌ Для диаризации нужен HF токен: --hf-token или переменная HF_TOKEN")
        print("   Либо запустите с --no-diarize")
        return 1

    os.makedirs(args.output_dir, exist_ok=True)
    base_name = Path(args.input).stem

    try:
        # 1. Препроцессинг
        preprocessor = AudioPreprocessor(args.denoise, args.denoise_strength)
        preprocessed_path = os.path.join(args.output_dir, f"{base_name}_preprocessed.wav")
        preprocessed_path = preprocessor.preprocess(args.input, preprocessed_path)

        # 2. Чанкинг
        chunker = AudioChunker(target_duration=args.chunk_duration)
        chunks = chunker.create_chunks(preprocessed_path, args.output_dir)

        # 3. Транскрибация чанков + alignment
        segments, _ = transcribe_chunks(
            chunks, args.model, args.device, args.compute_type,
            args.language, args.batch_size,
        )

        # 4-5. Диаризация на полной (препроцессированной) записи + сопоставление
        if not args.no_diarize:
            segments = diarize_full_audio(
                preprocessed_path, segments, args.device, args.hf_token,
                args.num_speakers, args.min_speakers, args.max_speakers,
            )

        # 6. Сохранение
        print("\n" + "=" * 70)
        print("💾 СОХРАНЕНИЕ")
        print("=" * 70)
        txt_path = os.path.join(args.output_dir, f"{base_name}_transcription.txt")
        json_path = os.path.join(args.output_dir, f"{base_name}_transcription.json")
        save_txt(segments, txt_path)
        save_json(segments, json_path)
        print_preview(segments)

        print("\n✅ ГОТОВО")
        return 0

    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())