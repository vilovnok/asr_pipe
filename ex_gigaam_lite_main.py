#!/usr/bin/env python3
"""
GigaAM v4 RNNT + WhisperX raw alignment + pyannote diarization pipeline.

Outputs per audio file:
  results/<name>_<tag>_raw_diarization.json
  results/<name>_<tag>_raw_diarization.txt
  results/<name>_<tag>_full_raw.txt
  results/<name>_<tag>_e2e_word_timestamps.json

Raw text is aligned with WhisperX only as an internal timing aid, then assigned
to pyannote speaker turns. E2E word timestamps are saved separately and do not
receive speaker labels.

Optional --use-embeddings performs experimental re-clustering of pyannote
turn embeddings. It is not guaranteed to improve diarization accuracy.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile

try:
    import torch
except ImportError:
    print("ERROR: torch is not installed. Install torch and torchaudio.")
    sys.exit(1)

try:
    import gigaam
except ImportError:
    print("ERROR: gigaam is not installed. Install the GigaAM repository.")
    sys.exit(1)

try:
    import whisperx
    WHISPERX_AVAILABLE = True
except ImportError:
    whisperx = None
    WHISPERX_AVAILABLE = False

try:
    from pyannote.audio import Pipeline as PyannotePipeline
    PYANNOTE_AVAILABLE = True
except ImportError:
    PyannotePipeline = None
    PYANNOTE_AVAILABLE = False

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    nr = None
    NOISEREDUCE_AVAILABLE = False

SAMPLE_RATE = 16000
GIGAAM_MAX_CHUNK_SECONDS = 25
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"


def print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def format_time(seconds: Optional[float]) -> str:
    seconds = float(seconds or 0.0)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def build_file_tag(
    denoise_enabled: bool,
    denoise_strength: float,
    model_version: str,
    use_embeddings: bool = False,
) -> str:
    strength = denoise_strength if denoise_enabled else 0.0
    value = f"{strength:.2f}".rstrip("0").rstrip(".") or "0"
    tag = f"dn{value}_{model_version}_raw_diar_e2e_words"
    return tag + ("_emb" if use_embeddings else "")


def check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found. Install it and make sure it is on PATH."
        )


def build_atempo_chain(tempo: float) -> str:
    if tempo <= 0:
        raise ValueError("tempo must be greater than zero")
    filters = []
    remaining = tempo
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    filters.append(f"atempo={remaining:.6f}")
    return ",".join(filters)


def convert_to_wav(
    input_path: str,
    output_path: str,
    tempo: float = 1.0,
) -> str:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", input_path]
    if tempo != 1.0:
        cmd += ["-filter:a", build_atempo_chain(tempo)]
    cmd += ["-ar", str(SAMPLE_RATE), "-ac", "1", "-sample_fmt", "s16", output_path]
    subprocess.run(cmd, check=True)
    return output_path


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    data = audio.astype(np.float32)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 0:
        data = data / peak * 32767.0 * 0.90
    return np.clip(data, -32768, 32767).astype(np.int16)


class AudioPreprocessor:
    def __init__(
        self,
        denoise: bool = False,
        denoise_strength: float = 0.5,
        tempo: float = 1.0,
    ):
        if not 0.0 <= denoise_strength <= 1.0:
            raise ValueError("denoise-strength must be between 0 and 1")
        self.denoise = denoise
        self.denoise_strength = denoise_strength
        self.tempo = tempo

    def preprocess(self, input_path: str, output_path: str) -> str:
        print_section("AUDIO PREPROCESSING")
        temp_path = output_path.replace(".wav", "_converted.wav")
        convert_to_wav(input_path, temp_path, self.tempo)
        sr, audio = wavfile.read(temp_path)

        if audio.ndim == 2:
            audio = audio.astype(np.float32).mean(axis=1)
        if sr != SAMPLE_RATE:
            raise RuntimeError(f"Expected {SAMPLE_RATE} Hz after ffmpeg, got {sr}")

        if self.denoise:
            if not NOISEREDUCE_AVAILABLE:
                print("WARNING: noisereduce is unavailable; skipping denoising.")
            else:
                print("Applying stationary noise reduction...")
                audio = nr.reduce_noise(
                    y=audio.astype(np.float32),
                    sr=sr,
                    stationary=True,
                    prop_decrease=self.denoise_strength,
                )

        audio = normalize_audio(audio)
        wavfile.write(output_path, sr, audio)
        os.remove(temp_path)
        print(f"Preprocessed audio: {output_path} ({len(audio) / sr:.1f}s)")
        return output_path


class AudioChunker:
    """Split audio near silence, while strictly keeping chunks <= 25 seconds."""

    def __init__(
        self,
        target_duration: int = 20,
        min_silence_len: float = 0.45,
        max_chunk_seconds: int = GIGAAM_MAX_CHUNK_SECONDS,
    ):
        if target_duration < 1:
            raise ValueError("chunk-duration must be at least 1 second")
        if target_duration > max_chunk_seconds:
            raise ValueError(f"chunk-duration cannot exceed {max_chunk_seconds}s")
        self.target_duration = target_duration
        self.min_silence_len = min_silence_len
        self.max_chunk_seconds = max_chunk_seconds

    def find_silences(self, audio: np.ndarray, sr: int) -> List[Tuple[int, int]]:
        window = max(1, int(0.05 * sr))
        hop = max(1, window // 2)
        if len(audio) < window:
            return []
        rms = np.array([
            np.sqrt(np.mean(audio[i:i + window].astype(np.float64) ** 2))
            for i in range(0, len(audio) - window + 1, hop)
        ])
        if not len(rms):
            return []
        threshold = max(float(np.percentile(rms, 20)), 1.0)
        silent = rms <= threshold
        min_frames = max(1, int(self.min_silence_len * sr / hop))
        silences = []
        start = None
        for i, is_silent in enumerate(silent):
            if is_silent and start is None:
                start = i
            elif not is_silent and start is not None:
                if i - start >= min_frames:
                    silences.append((int(start * hop), int(i * hop)))
                start = None
        if start is not None and len(silent) - start >= min_frames:
            silences.append((int(start * hop), len(audio)))
        return silences

    def split_points(self, audio: np.ndarray, sr: int) -> List[int]:
        total = len(audio)
        target = self.target_duration * sr
        max_samples = self.max_chunk_seconds * sr
        min_samples = max(sr, int(self.target_duration * 0.5 * sr))
        silences = self.find_silences(audio, sr)
        points = [0]
        current = 0

        while current < total:
            if total - current <= max_samples:
                points.append(total)
                break

            target_pos = min(current + target, current + max_samples)
            lower = current + min_samples
            upper = min(current + max_samples, total)
            candidates = [
                (a + b) // 2 for a, b in silences
                if lower <= (a + b) // 2 <= upper
            ]
            if candidates:
                cut = min(candidates, key=lambda x: abs(x - target_pos))
            else:
                cut = upper
            if cut <= current:
                cut = min(current + max_samples, total)
            points.append(cut)
            current = cut

        if points[-1] != total:
            points.append(total)
        return points

    def create_chunks(
        self,
        audio_path: str,
        chunks_dir: str,
        file_tag: str,
    ) -> List[Dict]:
        print_section("AUDIO CHUNKING")
        sr, audio = wavfile.read(audio_path)
        if audio.ndim == 2:
            audio = audio.mean(axis=1).astype(audio.dtype)
        points = self.split_points(audio, sr)
        os.makedirs(chunks_dir, exist_ok=True)

        chunks = []
        for idx, (start, end) in enumerate(zip(points[:-1], points[1:])):
            if end <= start:
                continue
            path = os.path.join(chunks_dir, f"chunk_{idx:04d}_{file_tag}.wav")
            wavfile.write(path, sr, audio[start:end])
            chunks.append({"path": path, "offset": start / sr})
            print(f"Chunk {idx + 1}: {(end - start) / sr:.2f}s")
        print(f"Created {len(chunks)} chunks in {chunks_dir}")
        return chunks


class GigaAMModel:
    def __init__(self, model_version: str = "v4_rnnt", device: str = "cpu"):
        self.model_version = model_version
        self.device = device
        self.model = None

    def load(self):
        if self.model is None:
            print_section(f"LOADING GigaAM {self.model_version}")
            self.model = gigaam.load_model(self.model_version)
            if self.device == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("--device cuda was selected, but CUDA is unavailable")
                if hasattr(self.model, "to"):
                    self.model = self.model.to("cuda")
            print("GigaAM loaded.")

    @staticmethod
    def _text_from_result(item) -> str:
        if item is None:
            return ""
        if isinstance(item, str):
            return item.strip()
        return str(getattr(item, "text", "") or "").strip()

    def transcribe_audio(self, audio_path: str) -> Dict:
        result = self.model.transcribe(audio_path, word_timestamps=True)
        raw_text = self._text_from_result(result.get("raw"))
        e2e_text = self._text_from_result(result.get("e2e"))

        e2e_words = []
        e2e_result = result.get("e2e")
        for word in getattr(e2e_result, "words", []) or []:
            start = getattr(word, "start", None)
            end = getattr(word, "end", None)
            text = str(getattr(word, "text", "") or "").strip()
            if start is None or end is None or not text:
                continue
            e2e_words.append({
                "start": float(start),
                "end": float(end),
                "text": text,
            })

        return {
            "raw_text": raw_text,
            "e2e_text": e2e_text,
            "e2e_words": e2e_words,
        }

    def unload(self):
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class RawAligner:
    """WhisperX forced alignment for GigaAM RAW text (not E2E text)."""

    def __init__(self, language: str = "ru", device: str = "cpu"):
        if not WHISPERX_AVAILABLE:
            raise RuntimeError("WhisperX is required to align RAW text.")
        self.language = language
        self.device = device
        self.model = None
        self.metadata = None

    def load(self):
        if self.model is None:
            print_section("LOADING WHISPERX ALIGNMENT MODEL")
            self.model, self.metadata = whisperx.load_align_model(
                language_code=self.language,
                device=self.device,
            )

    def align_chunk(self, audio_path: str, raw_text: str) -> List[Dict]:
        if not raw_text.strip():
            return []
        self.load()
        audio = whisperx.load_audio(audio_path)
        duration = len(audio) / SAMPLE_RATE
        aligned = whisperx.align(
            [{"start": 0.0, "end": duration, "text": raw_text}],
            self.model,
            self.metadata,
            audio,
            self.device,
            return_char_alignments=False,
        )
        words = []
        for item in aligned.get("word_segments", []):
            start, end = item.get("start"), item.get("end")
            text = str(item.get("word", "")).strip()
            if start is None or end is None or not text:
                continue
            words.append({
                "start": float(start),
                "end": float(end),
                "text": text,
            })
        return words

    def unload(self):
        self.model = None
        self.metadata = None


def transcribe_chunks(
    chunks: List[Dict],
    model: GigaAMModel,
    raw_aligner: Optional[RawAligner],
) -> Dict:
    print_section("GigaAM TRANSCRIPTION")
    raw_texts, e2e_texts = [], []
    raw_words, e2e_words = [], []

    for idx, chunk in enumerate(chunks, 1):
        print(f"[{idx}/{len(chunks)}] {Path(chunk['path']).name}")
        try:
            result = model.transcribe_audio(chunk["path"])
        except Exception as exc:
            print(f"  GigaAM chunk failed: {exc}")
            traceback.print_exc()
            continue

        offset = float(chunk["offset"])
        raw_text = result["raw_text"]
        e2e_text = result["e2e_text"]
        if raw_text:
            raw_texts.append(raw_text)
            if raw_aligner is not None:
                try:
                    aligned = raw_aligner.align_chunk(chunk["path"], raw_text)
                    for word in aligned:
                        raw_words.append({
                            **word,
                            "start": offset + word["start"],
                            "end": offset + word["end"],
                        })
                    print(f"  RAW alignment: {len(aligned)} words")
                except Exception as exc:
                    print(f"  WARNING: RAW alignment failed; keeping RAW text. {exc}")
                    traceback.print_exc()
            else:
                print("  WARNING: WhisperX unavailable; RAW words cannot be time-aligned.")

        if e2e_text:
            e2e_texts.append(e2e_text)
        for word in result["e2e_words"]:
            e2e_words.append({
                **word,
                "start": offset + word["start"],
                "end": offset + word["end"],
            })
        print(f"  E2E timestamps: {len(result['e2e_words'])} words")

    raw_words.sort(key=lambda x: x["start"])
    e2e_words.sort(key=lambda x: x["start"])
    return {
        "raw_text": " ".join(raw_texts).strip(),
        "e2e_text": " ".join(e2e_texts).strip(),
        "raw_words": raw_words,
        "e2e_words": e2e_words,
    }


def diarize_full_audio(
    audio_path: str,
    device: str,
    hf_token: str,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> List[Dict]:
    if not PYANNOTE_AVAILABLE:
        raise RuntimeError("pyannote.audio is unavailable.")
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required for pyannote model access.")

    print_section("FULL RECORDING DIARIZATION (pyannote)")
    pipeline = PyannotePipeline.from_pretrained(
        DIARIZATION_MODEL,
        token=hf_token,
    )
    if pipeline is None:
        raise RuntimeError(f"Could not load {DIARIZATION_MODEL}")

    if device == "cuda":
        pipeline.to(torch.device("cuda"))

    kwargs = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers
    else:
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

    output = pipeline(audio_path, **kwargs)
    diarization = getattr(output, "speaker_diarization", output)
    segments = [
        {
            "start": float(turn.start),
            "end": float(turn.end),
            "speaker": str(speaker),
        }
        for turn, speaker in diarization
    ]
    print(f"Found {len(set(x['speaker'] for x in segments))} speakers, "
          f"{len(segments)} speech turns.")
    return segments


def improve_diarization_with_embeddings(
    audio_path: str,
    initial_segments: List[Dict],
    device: str,
    hf_token: str,
) -> List[Dict]:
    """
    Optional experimental refinement. Embeddings are extracted per pyannote
    turn and clustered into the same number of clusters as the initial
    diarization. Short/failed turns retain their original speaker label.
    This can help or hurt; compare against the unrefined baseline.
    """
    if len(initial_segments) < 2:
        return initial_segments

    try:
        from pyannote.audio import Inference, Model
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.metrics.pairwise import cosine_similarity
        import torch as torch_module

        print_section("EXPERIMENTAL SPEAKER-EMBEDDING REFINEMENT")
        print("Loading pyannote/embedding...")
        embedding_model = Model.from_pretrained(
            "pyannote/embedding",
            token=hf_token,
        )
        if embedding_model is None:
            raise RuntimeError("Could not load pyannote/embedding")
        inference = Inference(embedding_model, window="whole")
        if device == "cuda":
            inference.to(torch_module.device("cuda"))

        sr, audio = wavfile.read(audio_path)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        else:
            audio = audio.astype(np.float32)
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            if peak > 1.5:
                audio /= 32768.0

        vectors, vector_indices = [], []
        for idx, seg in enumerate(initial_segments):
            start = max(0, int(seg["start"] * sr))
            end = min(len(audio), int(seg["end"] * sr))
            if end <= start or (end - start) / sr < 0.8:
                continue
            waveform = torch_module.from_numpy(audio[start:end]).float().unsqueeze(0)
            try:
                embedding = inference({
                    "waveform": waveform,
                    "sample_rate": sr,
                })
                vector = np.asarray(embedding).reshape(-1)
                if vector.size and np.all(np.isfinite(vector)):
                    vectors.append(vector)
                    vector_indices.append(idx)
            except Exception as exc:
                print(f"Embedding failed for turn {idx}: {exc}")

        original_speakers = sorted({s["speaker"] for s in initial_segments})
        n_clusters = len(original_speakers)
        if len(vectors) < max(2, n_clusters):
            print("Not enough valid turn embeddings; keeping original diarization.")
            return initial_segments

        matrix = np.vstack(vectors)
        n_clusters = min(n_clusters, len(matrix))
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="cosine",
            linkage="average",
        )
        labels = clustering.fit_predict(matrix)

        # Map arbitrary cluster IDs back to original speaker IDs using maximum
        # overlap/count agreement (Hungarian assignment).
        from scipy.optimize import linear_sum_assignment
        cluster_ids = sorted(set(int(x) for x in labels))
        score = np.zeros((len(original_speakers), len(cluster_ids)), dtype=np.float64)
        speaker_to_row = {speaker: i for i, speaker in enumerate(original_speakers)}
        cluster_to_col = {cluster: i for i, cluster in enumerate(cluster_ids)}
        for idx, label in zip(vector_indices, labels):
            old = initial_segments[idx]["speaker"]
            score[speaker_to_row[old], cluster_to_col[int(label)]] += 1.0
        rows, cols = linear_sum_assignment(-score)
        cluster_to_speaker = {
            cluster_ids[col]: original_speakers[row]
            for row, col in zip(rows, cols)
        }

        refined = [dict(seg) for seg in initial_segments]
        changed = 0
        for idx, label in zip(vector_indices, labels):
            new_speaker = cluster_to_speaker.get(int(label))
            if new_speaker is not None:
                if refined[idx]["speaker"] != new_speaker:
                    changed += 1
                refined[idx]["speaker"] = new_speaker

        print(f"Embeddings extracted: {len(vectors)} / {len(initial_segments)} turns.")
        print(f"Speaker labels changed: {changed}.")
        return refined

    except Exception as exc:
        print(f"WARNING: embedding refinement failed; using pyannote baseline: {exc}")
        traceback.print_exc()
        return initial_segments


def assign_raw_speakers(
    raw_words: List[Dict],
    diar_segments: List[Dict],
) -> List[Dict]:
    result = []
    for word in raw_words:
        start, end = word["start"], word["end"]
        overlaps: Dict[str, float] = {}
        for diar in diar_segments:
            overlap = max(0.0, min(end, diar["end"]) - max(start, diar["start"]))
            if overlap > 0:
                speaker = diar["speaker"]
                overlaps[speaker] = overlaps.get(speaker, 0.0) + overlap
        speaker = max(overlaps.items(), key=lambda x: x[1])[0] if overlaps else "SPEAKER_UNKNOWN"
        result.append({**word, "speaker": speaker})
    return result


def group_raw_words_by_speaker(
    words: List[Dict],
    max_gap: float = 1.0,
) -> List[Dict]:
    if not words:
        return []
    words = sorted(words, key=lambda x: x["start"])
    segments = []
    current = {
        "start": words[0]["start"],
        "end": words[0]["end"],
        "speaker": words[0]["speaker"],
        "text": words[0]["text"],
    }
    for word in words[1:]:
        gap = word["start"] - current["end"]
        if word["speaker"] == current["speaker"] and gap <= max_gap:
            current["end"] = max(current["end"], word["end"])
            current["text"] += " " + word["text"]
        else:
            segments.append(current)
            current = {
                "start": word["start"],
                "end": word["end"],
                "speaker": word["speaker"],
                "text": word["text"],
            }
    segments.append(current)
    return segments


def rescale_times(items: List[Dict], factor: float) -> List[Dict]:
    if factor == 1.0:
        return items
    result = []
    for item in items:
        copy = dict(item)
        if copy.get("start") is not None:
            copy["start"] *= factor
        if copy.get("end") is not None:
            copy["end"] *= factor
        result.append(copy)
    return result


def save_raw_outputs(segments: List[Dict], json_path: str, txt_path: str) -> None:
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([
            {
                "start": round(float(s["start"]), 3),
                "end": round(float(s["end"]), 3),
                "speaker": s.get("speaker", "SPEAKER_UNKNOWN"),
                "text": s.get("text", "").strip(),
            }
            for s in segments
        ], f, ensure_ascii=False, indent=2)

    with open(txt_path, "w", encoding="utf-8") as f:
        current_speaker = None
        for seg in segments:
            speaker = seg.get("speaker", "SPEAKER_UNKNOWN")
            if speaker != current_speaker:
                f.write(f"\n[{speaker}]\n")
                current_speaker = speaker
            f.write(f"{format_time(seg.get('start'))} | {seg['text'].strip()}\n")


def save_word_timestamps(words: List[Dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([
            {
                "start": round(float(w["start"]), 3),
                "end": round(float(w["end"]), 3),
                "text": w["text"],
            }
            for w in words
        ], f, ensure_ascii=False, indent=2)


def save_text(text: str, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.strip())


def print_preview(segments: List[Dict], max_lines: int = 15) -> None:
    print_section("RAW DIARIZATION PREVIEW")
    for idx, seg in enumerate(segments[:max_lines]):
        print(f"[{seg.get('speaker', 'SPEAKER_UNKNOWN')}] "
              f"{format_time(seg.get('start'))} | {seg.get('text', '').strip()}")
    if len(segments) > max_lines:
        print("... (see output files for the full result)")


def process_single_audio(
    audio_path: str,
    output_dir: str,
    model: GigaAMModel,
    raw_aligner: Optional[RawAligner],
    chunk_duration: int,
    denoise: bool,
    denoise_strength: float,
    hf_token: str,
    diarize: bool = True,
    use_embeddings: bool = False,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    tempo: float = 1.0,
    overwrite: bool = False,
) -> Tuple[Optional[List[Dict]], Optional[Dict[str, str]]]:
    base = Path(audio_path).stem
    tag = build_file_tag(denoise, denoise_strength, model.model_version, use_embeddings)
    chunks_dir = os.path.join(output_dir, "chunks", f"{base}_{tag}")
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    paths = {
        "chunks_dir": chunks_dir,
        "json_path": os.path.join(results_dir, f"{base}_{tag}_raw_diarization.json"),
        "txt_path": os.path.join(results_dir, f"{base}_{tag}_raw_diarization.txt"),
        "full_raw_path": os.path.join(results_dir, f"{base}_{tag}_full_raw.txt"),
        "e2e_json_path": os.path.join(results_dir, f"{base}_{tag}_e2e_word_timestamps.json"),
    }

    required = [paths["json_path"], paths["txt_path"], paths["full_raw_path"], paths["e2e_json_path"]]
    if not overwrite and all(os.path.exists(p) for p in required):
        print(f"Using cached results for {base}")
        with open(paths["json_path"], "r", encoding="utf-8") as f:
            return json.load(f), paths

    try:
        print_section(f"PROCESSING {base}")
        with tempfile.TemporaryDirectory(prefix=f"gigaam_{base}_") as tmp:
            preprocessed = os.path.join(tmp, f"{base}_preprocessed.wav")
            AudioPreprocessor(denoise, denoise_strength, tempo).preprocess(
                audio_path, preprocessed
            )
            chunks = AudioChunker(chunk_duration).create_chunks(
                preprocessed, chunks_dir, tag
            )
            if not chunks:
                raise RuntimeError("No audio chunks were created.")

            transcription = transcribe_chunks(chunks, model, raw_aligner)
            diar_segments = []
            if diarize:
                diar_segments = diarize_full_audio(
                    preprocessed,
                    model.device,
                    hf_token,
                    num_speakers,
                    min_speakers,
                    max_speakers,
                )
                if use_embeddings and diar_segments:
                    diar_segments = improve_diarization_with_embeddings(
                        preprocessed,
                        diar_segments,
                        model.device,
                        hf_token,
                    )

            if transcription["raw_words"]:
                if diarize and diar_segments:
                    word_speakers = assign_raw_speakers(
                        transcription["raw_words"], diar_segments
                    )
                else:
                    word_speakers = [
                        {**word, "speaker": "SPEAKER_UNKNOWN"}
                        for word in transcription["raw_words"]
                    ]
                raw_segments = group_raw_words_by_speaker(word_speakers)
            else:
                raw_segments = []

            raw_text = transcription["raw_text"]
            e2e_words = transcription["e2e_words"]

        # ffmpeg atempo speeds up/slows down the processed audio.
        # Multiply timestamps by tempo to restore original recording time.
        raw_segments = rescale_times(raw_segments, tempo)
        e2e_words = rescale_times(e2e_words, tempo)

        save_raw_outputs(raw_segments, paths["json_path"], paths["txt_path"])
        save_text(raw_text, paths["full_raw_path"])
        save_word_timestamps(e2e_words, paths["e2e_json_path"])

        print(f"Chunks: {paths['chunks_dir']}")
        print(f"RAW diarization JSON: {paths['json_path']}")
        print(f"RAW diarization TXT: {paths['txt_path']}")
        print(f"Full RAW text: {paths['full_raw_path']}")
        print(f"E2E word timestamps: {paths['e2e_json_path']}")
        if not transcription["raw_words"] and raw_text:
            print("WARNING: RAW text was saved, but RAW alignment failed/unavailable; "
                  "speaker-attributed RAW segments are empty.")
        return raw_segments, paths

    except Exception as exc:
        print(f"ERROR processing {base}: {exc}")
        traceback.print_exc()
        return None, None


def run_single(args, input_path: Path, model: GigaAMModel, raw_aligner: Optional[RawAligner]) -> int:
    segments, paths = process_single_audio(
        str(input_path), args.output_dir, model, raw_aligner,
        args.chunk_duration, args.denoise, args.denoise_strength,
        args.hf_token, diarize=not args.no_diarize,
        use_embeddings=args.use_embeddings,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        tempo=args.tempo, overwrite=args.overwrite,
    )
    if segments is None:
        return 1
    print_preview(segments)
    print("\nDONE")
    print(f"Chunks: {paths['chunks_dir']}")
    print(f"RAW transcript: {paths['txt_path']}")
    print(f"RAW JSON: {paths['json_path']}")
    return 0


def run_batch(args, input_dir: Path, model: GigaAMModel, raw_aligner: Optional[RawAligner]) -> int:
    extensions = {x.lower() if x.startswith(".") else f".{x.lower()}" for x in args.extensions}
    audio_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )
    if not audio_files:
        print(f"No audio files found in {input_dir}")
        return 1

    print_section("BATCH AUDIO PROCESSING")
    print(f"Files: {len(audio_files)}")
    print(f"Model: {args.model_version}; device: {args.device}")
    results = []
    for idx, audio_path in enumerate(audio_files, 1):
        print(f"\n[{idx}/{len(audio_files)}] {audio_path.name}")
        segments, _ = process_single_audio(
            str(audio_path), args.output_dir, model, raw_aligner,
            args.chunk_duration, args.denoise, args.denoise_strength,
            args.hf_token, diarize=not args.no_diarize,
            use_embeddings=args.use_embeddings,
            num_speakers=args.num_speakers,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
            tempo=args.tempo, overwrite=args.overwrite,
        )
        results.append({
            "file": audio_path.name,
            "status": "success" if segments is not None else "error",
        })

    print_section("BATCH SUMMARY")
    print(f"Processed: {len(results)}")
    print(f"Success: {sum(x['status'] == 'success' for x in results)}")
    print(f"Errors: {sum(x['status'] == 'error' for x in results)}")
    print(f"Chunks: {os.path.join(args.output_dir, 'chunks')}")
    print(f"Results: {os.path.join(args.output_dir, 'results')}")
    return 0 if all(x["status"] == "success" for x in results) else 1


def parse_args():
    parser = argparse.ArgumentParser(
        description="GigaAM transcription + RAW speaker diarization + E2E word timestamps"
    )
    parser.add_argument("input", help="Audio file or directory")
    parser.add_argument("--output-dir", default="data/output/gigaam")
    parser.add_argument("--model-version", default="v4_rnnt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--chunk-duration", type=int, default=20,
                        help="Target chunk duration in seconds (maximum 25)")
    parser.add_argument("--denoise", action="store_true")
    parser.add_argument("--denoise-strength", type=float, default=0.5)
    parser.add_argument("--tempo", type=float, default=1.0)
    parser.add_argument("--no-diarize", action="store_true")
    parser.add_argument("--use-embeddings", action="store_true",
                        help="Experimental speaker-embedding re-clustering")
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                        help="Hugging Face token; alternatively set HF_TOKEN")
    parser.add_argument("--extensions", nargs="+",
                        default=[".mp3", ".wav", ".m4a", ".flac"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    check_ffmpeg()

    if args.chunk_duration < 1 or args.chunk_duration > GIGAAM_MAX_CHUNK_SECONDS:
        print(f"--chunk-duration must be between 1 and {GIGAAM_MAX_CHUNK_SECONDS}.")
        return 2
    if args.tempo <= 0:
        print("--tempo must be greater than zero.")
        return 2
    if not 0.0 <= args.denoise_strength <= 1.0:
        print("--denoise-strength must be between 0 and 1.")
        return 2

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input path does not exist: {input_path}")
        return 2
    if not input_path.is_file() and not input_path.is_dir():
        print("Input must be a file or directory.")
        return 2

    if not args.no_diarize:
        if not PYANNOTE_AVAILABLE:
            print("pyannote.audio is not installed. Use --no-diarize or install it.")
            return 2
        if not args.hf_token:
            print("Set HF_TOKEN or pass --hf-token for pyannote access.")
            return 2

    if args.use_embeddings and args.no_diarize:
        print("WARNING: --use-embeddings ignored because diarization is disabled.")
        args.use_embeddings = False

    if args.use_embeddings:
        try:
            import sklearn  # noqa: F401
        except ImportError:
            print("scikit-learn is required for --use-embeddings: pip install scikit-learn")
            return 2

    if not WHISPERX_AVAILABLE:
        print("WARNING: WhisperX is unavailable. GigaAM RAW text and E2E timestamps "
              "can be produced, but RAW word-level alignment/RAW speaker segments "
              "cannot be generated. Install whisperx to enable RAW diarization output.")
        raw_aligner = None
    else:
        # CPU alignment reduces VRAM contention with GigaAM and pyannote.
        raw_aligner = RawAligner(language="ru", device="cpu")

    os.makedirs(args.output_dir, exist_ok=True)
    model = GigaAMModel(args.model_version, args.device)

    try:
        model.load()
        if input_path.is_dir():
            return run_batch(args, input_path, model, raw_aligner)
        return run_single(args, input_path, model, raw_aligner)
    finally:
        if raw_aligner is not None:
            raw_aligner.unload()
        model.unload()


if __name__ == "__main__":
    sys.exit(main())
