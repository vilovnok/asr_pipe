#!/usr/bin/env python3
"""
Batch whisperX alignment: MP3 + готовая транскрипция из Excel → Excel с пословными таймкодами.

Короткие записи (<= --max-single-sec) выравниваются одним сегментом.
Длинные: сначала whisperX ASR даёт грубые сегменты с таймкодами, эталонный текст
раскладывается по ним через выравнивание последовательностей слов, затем каждый
кусок выравнивается wav2vec2. Так выравнивание не деградирует и не падает по памяти
на часовых записях.
"""

import argparse
import difflib
import os
import re
import ssl
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests
import torch
import urllib3
import whisperx

# Отключение SSL verification для корпоративной сети
ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

_original_request = requests.Session.request
def _patched_request(self, *args, **kwargs):
    kwargs["verify"] = False
    return _original_request(self, *args, **kwargs)
requests.Session.request = _patched_request

os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")

SAMPLE_RATE = 16000
EXCEL_CELL_LIMIT = 32000


def normalize(word: str) -> str:
    w = word.lower().replace("ё", "е")
    return re.sub(r"[^\w]", "", w)


def extract_audio_id(filename: str) -> str:
    """'1 (1).mp3' → '1'"""
    name = Path(filename).stem
    return name.split()[0].split("(")[0].strip()


def build_segments(ref_text: str, asr_segments: List[Dict], audio_dur: float) -> Optional[List[Dict]]:
    """Раскладывает эталонный текст по сегментам ASR (по совпадающим словам)."""
    ref_words = ref_text.split()
    ref_norm = [normalize(w) for w in ref_words]

    asr_norm, asr_seg_idx = [], []
    for si, seg in enumerate(asr_segments):
        for w in seg["text"].split():
            n = normalize(w)
            if n:
                asr_norm.append(n)
                asr_seg_idx.append(si)

    assign: List[Optional[int]] = [None] * len(ref_words)
    sm = difflib.SequenceMatcher(None, ref_norm, asr_norm, autojunk=False)
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            assign[a + k] = asr_seg_idx[b + k]

    # Несовпавшие слова → к предыдущему сегменту (в начале — к первому найденному)
    last = None
    for i in range(len(assign)):
        if assign[i] is None:
            assign[i] = last
        else:
            last = assign[i]
    first = next((x for x in assign if x is not None), None)
    if first is None:
        return None
    assign = [first if x is None else x for x in assign]

    groups = []  # [(asr_seg_idx, [words])]
    for w, si in zip(ref_words, assign):
        if groups and groups[-1][0] == si:
            groups[-1][1].append(w)
        else:
            groups.append((si, [w]))

    segments = []
    for gi, (si, words) in enumerate(groups):
        start = 0.0 if gi == 0 else asr_segments[si]["start"]
        end = asr_segments[groups[gi + 1][0]]["start"] if gi + 1 < len(groups) else audio_dur
        segments.append({"start": start, "end": max(end, start + 0.1), "text": " ".join(words)})
    return segments


def extract_words(aligned: Dict) -> List[Dict]:
    """Слова с таймкодами; слова без таймкодов (цифры, символы) интерполируются по соседям."""
    words = []
    for seg in aligned["segments"]:
        for w in seg.get("words", []):
            words.append({
                "word": w.get("word", ""),
                "start": w.get("start"),
                "end": w.get("end"),
                "score": w.get("score"),
                "interpolated": False,
            })

    known_start = [w["start"] for w in words]
    last_end = 0.0
    for i, w in enumerate(words):
        if w["start"] is None or w["end"] is None:
            nxt = next((s for s in known_start[i + 1:] if s is not None), None)
            if w["start"] is None:
                w["start"] = last_end
            if w["end"] is None:
                w["end"] = nxt if nxt is not None else w["start"]
            w["interpolated"] = True
        last_end = w["end"]

    for w in words:
        w["start"] = round(w["start"], 3)
        w["end"] = round(w["end"], 3)
    return words


def format_transcript_with_times(words: List[Dict]) -> str:
    return "\n".join(f"[{w['start']:.2f}s-{w['end']:.2f}s] {w['word']}" for w in words)


def process_batch(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    compute_type = args.compute_type or ("float16" if device == "cuda" else "int8")
    print(f"🖥️  Device: {device}, compute_type: {compute_type}")

    df = pd.read_excel(args.excel_path)
    if args.text_column not in df.columns:
        raise ValueError(f"Столбец '{args.text_column}' не найден. Доступные: {df.columns.tolist()}")
    id_column = args.filename_column if args.filename_column in df.columns else df.columns[0]

    print(f"📊 Загружен Excel: {len(df)} строк")
    print(f"📝 Столбец с ID: '{id_column}', с текстом: '{args.text_column}'")

    words_dir = Path(args.words_dir or Path(args.output).with_suffix("").as_posix() + "_words")
    words_dir.mkdir(parents=True, exist_ok=True)

    print("⏳ Загрузка модели выравнивания...")
    align_model, align_meta = whisperx.load_align_model(
        language_code=args.language, device=device, model_name=args.align_model
    )

    asr_model = None

    def get_asr():
        nonlocal asr_model
        if asr_model is None:
            print("⏳ Загрузка ASR-модели (для длинных записей)...")
            asr_model = whisperx.load_model(
                args.asr_model, device, compute_type=compute_type, language=args.language
            )
        return asr_model

    mp3_files = list(Path(args.audio_dir).glob("*.mp3"))
    print(f"🎵 Найдено MP3 файлов: {len(mp3_files)}")
    mp3_by_id = {}
    for f in mp3_files:
        mp3_by_id.setdefault(extract_audio_id(f.name), f)

    results = []
    for i, row in df.iterrows():
        audio_id = str(row[id_column]).strip()
        raw_text = row[args.text_column]
        prefix = f"\n[{i + 1}/{len(df)}]"

        if pd.isna(raw_text) or not str(raw_text).strip():
            print(f"{prefix} ⚠️  ID {audio_id}: нет текста, пропускаем")
            results.append({"audio_id": audio_id, "status": "no_text", "transcript_with_times": "", "word_count": 0})
            continue
        text = str(raw_text).strip()

        mp3_file = mp3_by_id.get(audio_id)
        if not mp3_file:
            print(f"{prefix} ❌ ID {audio_id}: MP3 не найден")
            results.append({"audio_id": audio_id, "status": "audio_not_found", "transcript_with_times": "", "word_count": 0})
            continue

        print(f"{prefix} 🔄 {mp3_file.name}")
        try:
            audio = whisperx.load_audio(str(mp3_file))  # ffmpeg → 16kHz mono float32
            dur = len(audio) / SAMPLE_RATE
            print(f"  ⏱️  Длительность: {dur:.1f}s")

            if dur <= args.max_single_sec:
                segments = [{"start": 0.0, "end": dur, "text": text}]
                mode = "single"
            else:
                print("  🗣️  ASR для опорных сегментов...")
                asr = get_asr().transcribe(audio, batch_size=args.batch_size, language=args.language)
                segments = build_segments(text, asr["segments"], dur)
                if not segments:
                    raise RuntimeError("текст не совпал с распознанным ASR ни по одному слову")
                mode = f"anchored ({len(segments)} сегм.)"

            print(f"  🎯 Выравнивание: {mode}")
            aligned = whisperx.align(
                segments, align_model, align_meta, audio, device, return_char_alignments=False
            )
            words = extract_words(aligned)

            words_csv = words_dir / f"{audio_id}_words.csv"
            pd.DataFrame(words).to_csv(words_csv, index=False)

            transcript_with_times = format_transcript_with_times(words)
            if len(transcript_with_times) > EXCEL_CELL_LIMIT:
                transcript_with_times = f"слишком длинно для ячейки Excel, см. {words_csv.name}"

            n_interp = sum(w["interpolated"] for w in words)
            print(f"  ✓ {len(words)} слов, интерполировано: {n_interp}")
            results.append({
                "audio_id": audio_id,
                "original_text": text,
                "transcript_with_times": transcript_with_times,
                "word_count": len(words),
                "interpolated_words": n_interp,
                "words_csv": str(words_csv),
                "status": "success",
            })

        except Exception as e:
            print(f"  ❌ Ошибка: {e}")
            results.append({"audio_id": audio_id, "status": f"error: {e}", "transcript_with_times": "", "word_count": 0})

        if device == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(results).to_excel(args.output, index=False)
    ok = sum(r["status"] == "success" for r in results)
    print(f"\n✅ Сохранено: {args.output} (пословные CSV: {words_dir})")
    print(f"📊 Успешно: {ok}/{len(results)}")


def main():
    p = argparse.ArgumentParser(description="Batch whisperX alignment: таймкоды для готовых транскрипций из Excel")
    p.add_argument("audio_dir", help="Папка с MP3")
    p.add_argument("excel_path", help="Excel с транскрипциями")
    p.add_argument("--text-column", required=True, help="Столбец с текстом")
    p.add_argument("--filename-column", help="Столбец с ID (по умолчанию первый)")
    p.add_argument("--output", "-o", default="output_with_timestamps.xlsx")
    p.add_argument("--words-dir", help="Куда писать пословные CSV (по умолчанию <output>_words/)")
    p.add_argument("--language", default="ru")
    p.add_argument("--align-model", default=None,
                   help="wav2vec2 для выравнивания: HF id или локальный путь (по умолчанию стандартная для языка)")
    p.add_argument("--asr-model", default="large-v3", help="Whisper для опорных сегментов: имя или локальный путь")
    p.add_argument("--max-single-sec", type=float, default=120.0,
                   help="Записи короче выравниваются одним сегментом, длиннее — через ASR-опоры")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default=None, help="cuda / cpu (по умолчанию авто)")
    p.add_argument("--compute-type", default=None, help="float16 / int8 (по умолчанию авто)")
    args = p.parse_args()

    print("🎯 whisperX forced alignment - Batch Processing")
    print("=" * 70)
    process_batch(args)


if __name__ == "__main__":
    main()