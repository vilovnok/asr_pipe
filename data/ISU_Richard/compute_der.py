#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Попарный расчёт DER (Diarization Error Rate) между эталонной колонкой
диаризации и списком колонок для сравнения - по аналогии с тем, как в этом
проекте уже считаются попарные WER/CER (см. audio_pipeline.py).

DER = (missed_detection + false_alarm + confusion) / общая_длительность_речи_в_эталоне

где для каждого момента времени:
  - missed_detection - эталон говорит, а гипотеза молчит;
  - false_alarm       - гипотеза говорит, а эталон молчит;
  - confusion         - говорят оба, но по итогам оптимального сопоставления
                        меток спикеров (Hungarian/венгерский алгоритм по
                        суммарному пересечению) это разные спикеры.

Реализация собственная (без pyannote.metrics, который тянет тяжёлые
зависимости) - использует только scipy.optimize.linear_sum_assignment.

Формат ячеек диаризации распознаётся автоматически, поддерживаются:
  1. "[Спикер N] 1.26s-3.80s: текст" построчно (наш формат,
     см. build_diar_timecodes.py) - таймкоды в чистых секундах;
  2. "[Руководитель] 00:00:01.254-00:00:02.196: текст" построчно (формат
     Whisper-пайплайна, audio_pipeline.py) - таймкоды HH:MM:SS.mmm;
  3. "[SPEAKER_00]\\n00:00:15.000 | текст\\n\\n[SPEAKER_01]\\n..." (формат
     Swagger/GigaAM-пайплайнов) - у сегмента есть только время начала, конец
     аппроксимируется началом следующего сегмента (последний сегмент строки -
     собственной длительностью не увеличивается, это единственное разумное
     приближение без реальной длительности аудио).

Если формат ячейки не распознан ни одним из парсеров - строка пропускается
(DER = None), это лучше, чем тихо посчитать неверное число.

Использование:
    python compute_der.py input.xlsx \\
        --reference-column "Человек_диаризация_таймкоды" \\
        --compare-columns "Заказчик_диаризация_таймкоды" "Whisper_диаризация" \\
        --output output.xlsx

    # Несколько эталонов и колонок сравнения за один запуск не поддерживаются
    # намеренно - для второго эталона запустите скрипт ещё раз с --output
    # уже собранного на предыдущем шаге файла.
"""

import argparse
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import openpyxl
from scipy.optimize import linear_sum_assignment

EPS = 1e-6

# Формат 1 и 2: "[спикер] t1-t2: текст" (t1/t2 - секунды с 's' или HH:MM:SS.mmm)
_BRACKET_RANGE_RE = re.compile(
    r"^\[(?P<speaker>[^\]]+)\]\s*(?P<t1>[\d:.]+)s?\s*-\s*(?P<t2>[\d:.]+)s?\s*:\s*(?P<text>.*)$"
)
# Формат 3: заголовок "[SPEAKER_00]" отдельной строкой
_HEADER_RE = re.compile(r"^\[(?P<speaker>[^\]]+)\]\s*$")
# Формат 3: строка данных "00:00:15.000 | текст" (без указания конца сегмента)
_TIME_PIPE_RE = re.compile(r"^(?P<t1>[\d:.]+)\s*\|\s*(?P<text>.*)$")


def _parse_time(raw: str) -> float:
    raw = raw.strip()
    if ":" in raw:
        parts = raw.split(":")
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
        if len(parts) == 2:
            m, s = parts
            return int(m) * 60 + float(s)
    return float(raw)


def parse_speaker_segments(text: Optional[str]) -> List[Dict]:
    """Возвращает [{'speaker','start','end','text'}, ...] или [], если текст
    пуст либо не соответствует ни одному известному формату."""
    if not text or not str(text).strip():
        return []
    text = str(text)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    # Формат 1/2: "[спикер] t1-t2: текст"
    bracket_matches = [(_BRACKET_RANGE_RE.match(ln), ln) for ln in lines]
    if sum(1 for m, _ in bracket_matches if m) >= max(1, len(lines) // 2):
        segments = []
        for m, ln in bracket_matches:
            if not m:
                continue
            try:
                start = _parse_time(m.group("t1"))
                end = _parse_time(m.group("t2"))
            except ValueError:
                continue
            segments.append({
                "speaker": m.group("speaker").strip(),
                "start": start,
                "end": max(end, start),
                "text": m.group("text").strip(),
            })
        if segments:
            return segments

    # Формат 3: заголовок спикера + строки "время | текст"
    segments = []
    current_speaker = None
    pending = []  # [{'speaker','start','text'}]
    for ln in lines:
        h = _HEADER_RE.match(ln)
        if h:
            current_speaker = h.group("speaker").strip()
            continue
        d = _TIME_PIPE_RE.match(ln)
        if d and current_speaker is not None:
            try:
                start = _parse_time(d.group("t1"))
            except ValueError:
                continue
            pending.append({"speaker": current_speaker, "start": start, "text": d.group("text").strip()})

    if pending:
        pending.sort(key=lambda s: s["start"])
        for i, seg in enumerate(pending):
            end = pending[i + 1]["start"] if i + 1 < len(pending) else seg["start"]
            segments.append({
                "speaker": seg["speaker"], "start": seg["start"],
                "end": max(end, seg["start"]), "text": seg["text"],
            })
    return segments


# ---------------------------------------------------------------------------
# Расчёт DER
# ---------------------------------------------------------------------------

def _build_speaker_mapping(ref_segments: List[Dict], hyp_segments: List[Dict]) -> Dict[str, str]:
    """Оптимальное сопоставление меток спикеров эталон<->гипотеза по
    суммарному пересечению по времени (венгерский алгоритм, максимизация
    суммарного overlap = минимизация confusion)."""
    ref_speakers = sorted({s["speaker"] for s in ref_segments})
    hyp_speakers = sorted({s["speaker"] for s in hyp_segments})
    if not ref_speakers or not hyp_speakers:
        return {}

    overlap = np.zeros((len(ref_speakers), len(hyp_speakers)))
    for i, rs in enumerate(ref_speakers):
        r_segs = [s for s in ref_segments if s["speaker"] == rs]
        for j, hs in enumerate(hyp_speakers):
            h_segs = [s for s in hyp_segments if s["speaker"] == hs]
            total = 0.0
            for r in r_segs:
                for h in h_segs:
                    total += max(0.0, min(r["end"], h["end"]) - max(r["start"], h["start"]))
            overlap[i, j] = total

    row_ind, col_ind = linear_sum_assignment(-overlap)
    mapping = {}
    for i, j in zip(row_ind, col_ind):
        if overlap[i, j] > 0:
            mapping[ref_speakers[i]] = hyp_speakers[j]
    return mapping


def compute_der(ref_segments: List[Dict], hyp_segments: List[Dict]) -> Optional[float]:
    """Возвращает DER (может быть > 1.0, это нормально для DER при большом
    false alarm) или None, если в эталоне нет речи вообще."""
    if not ref_segments:
        return None

    mapping = _build_speaker_mapping(ref_segments, hyp_segments)

    points = sorted({s["start"] for s in ref_segments} | {s["end"] for s in ref_segments}
                    | {s["start"] for s in hyp_segments} | {s["end"] for s in hyp_segments})

    total_ref = missed = false_alarm = confusion = 0.0
    for t0, t1 in zip(points, points[1:]):
        dur = t1 - t0
        if dur <= EPS:
            continue
        mid = (t0 + t1) / 2  # середина интервала - надёжнее для строгих сравнений границ
        active_ref = {s["speaker"] for s in ref_segments if s["start"] <= mid <= s["end"]}
        active_hyp = {s["speaker"] for s in hyp_segments if s["start"] <= mid <= s["end"]}

        if active_ref:
            total_ref += dur
        if active_ref and not active_hyp:
            missed += dur
        elif active_hyp and not active_ref:
            false_alarm += dur
        elif active_ref and active_hyp:
            mapped_hyps = {mapping.get(rs) for rs in active_ref}
            if not (mapped_hyps & active_hyp):
                confusion += dur

    if total_ref <= EPS:
        return None
    return (missed + false_alarm + confusion) / total_ref


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------

def _header_index(ws, header_name: str) -> Optional[int]:
    for cell in ws[1]:
        if cell.value == header_name:
            return cell.column
    return None


def process_workbook(input_path: str, reference_column: str, compare_columns: List[str],
                     output_path: str) -> None:
    wb = openpyxl.load_workbook(input_path)
    ws = wb.active

    ref_idx = _header_index(ws, reference_column)
    if ref_idx is None:
        raise ValueError(f"Эталонная колонка '{reference_column}' не найдена")

    for compare_column in compare_columns:
        cmp_idx = _header_index(ws, compare_column)
        if cmp_idx is None:
            print(f"⚠️  Пропускаю '{compare_column}': колонка не найдена")
            continue

        new_header = f"DER_{reference_column}_vs_{compare_column}"
        new_idx = ws.max_column + 1
        ws.cell(row=1, column=new_idx, value=new_header)

        computed, skipped = 0, 0
        for row_idx in range(2, ws.max_row + 1):
            ref_text = ws.cell(row=row_idx, column=ref_idx).value
            hyp_text = ws.cell(row=row_idx, column=cmp_idx).value
            ref_segments = parse_speaker_segments(ref_text)
            hyp_segments = parse_speaker_segments(hyp_text)
            der = compute_der(ref_segments, hyp_segments)
            if der is None:
                skipped += 1
            else:
                computed += 1
            ws.cell(row=row_idx, column=new_idx, value=round(der, 4) if der is not None else None)

        print(f"✓ '{new_header}': посчитано {computed}, пропущено {skipped}")

    wb.save(output_path)
    print(f"\n✅ Сохранено: {output_path}")


def main():
    p = argparse.ArgumentParser(
        description="Попарный расчёт DER между эталонной колонкой диаризации и списком колонок сравнения."
    )
    p.add_argument("input", help="Входной Excel")
    p.add_argument("--reference-column", "-r", required=True, help="Название эталонной колонки")
    p.add_argument("--compare-columns", "-c", nargs="+", required=True,
                   help="Название(я) колонок(и), с которыми сравнивать эталон")
    p.add_argument("--output", "-o", required=True, help="Путь для сохранения результата")
    args = p.parse_args()

    process_workbook(args.input, args.reference_column, args.compare_columns, args.output)


if __name__ == "__main__":
    main()