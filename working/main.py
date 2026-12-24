# main.py

import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()

import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(WORKSPACE_ROOT))

from nodes.node_01_transcription import run_transcription
from nodes.node_02_diarization import run_diarization
from nodes.node_03_word_timestamps import run_word_timestamps
from nodes.node_04_foreign_content import run_foreign_content


# ============================================================
# PIPELINE CONFIGURATION
# ============================================================

DEFAULT_INPUT_DIR = "./data/pool1"

NODE_01_OUTPUT_DIR = "./results/node_01"
NODE_02_OUTPUT_DIR = "./results/node_02"
NODE_03_OUTPUT_DIR = "./results/node_03"
NODE_04_OUTPUT_DIR = "./results/node_04"

# Node 01 / Node 03
DEFAULT_ASR_MODEL = "v4_rnnt"
DEFAULT_CHUNK_DURATION = 20

# Node 02
DEFAULT_DEVICE = "cuda"

# Node 04
DEFAULT_FOREIGN_PROVIDER = "sigma"
DEFAULT_FOREIGN_MODEL = "GigaChat-4-708B-A41B"
DEFAULT_FOREIGN_TEMPERATURE = 0.1


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Audio processing pipeline"
    )

    # --------------------------------------------------------
    # GENERAL
    # --------------------------------------------------------

    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        help="Directory with source audio files",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess existing results",
    )

    # --------------------------------------------------------
    # NODE 01 / NODE 03: GIGAAM
    # --------------------------------------------------------

    parser.add_argument(
        "--model",
        default=DEFAULT_ASR_MODEL,
        help="GigaAM model version",
    )

    parser.add_argument(
        "--chunk-duration",
        type=int,
        default=DEFAULT_CHUNK_DURATION,
        help="Target GigaAM chunk duration in seconds",
    )

    parser.add_argument(
        "--skip-transcription",
        action="store_true",
        help="Skip Node 01 and use existing Node 01 results",
    )

    # --------------------------------------------------------
    # NODE 02: DIARIZATION
    # --------------------------------------------------------

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=DEFAULT_DEVICE,
        help="Device for Pyannote diarization",
    )

    parser.add_argument(
        "--no-diarization",
        action="store_true",
        help="Disable Node 02 (speaker diarization)",
    )

    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Exact number of speakers, if known",
    )

    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Minimum number of speakers",
    )

    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Maximum number of speakers",
    )

    # --------------------------------------------------------
    # NODE 04: FOREIGN CONTENT
    # --------------------------------------------------------

    parser.add_argument(
        "--skip-foreign-content",
        action="store_true",
        help="Skip Node 04 (foreign-language extraction and alignment)",
    )

    parser.add_argument(
        "--foreign-provider",
        default=DEFAULT_FOREIGN_PROVIDER,
        help="LLM provider for Node 04",
    )

    parser.add_argument(
        "--foreign-model",
        default=DEFAULT_FOREIGN_MODEL,
        help="LLM model for Node 04",
    )

    parser.add_argument(
        "--foreign-temperature",
        type=float,
        default=DEFAULT_FOREIGN_TEMPERATURE,
        help="LLM temperature for Node 04",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # PIPELINE HEADER
    # --------------------------------------------------------

    print("\n")
    print("#" * 65)
    print("AUDIO PROCESSING PIPELINE")
    print("#" * 65)

    # ========================================================
    # RESULTS
    # ========================================================

    transcription_result = None
    diarization_result = None
    timestamps_result = None
    foreign_content_result = None

    # ========================================================
    # NODE 01: TRANSCRIPTION
    # ========================================================

    if not args.skip_transcription:

        print("\n[1/4] NODE 01: AUDIO TRANSCRIPTION")

        try:
            transcription_result = run_transcription(
                input_dir=args.input_dir,
                output_dir=NODE_01_OUTPUT_DIR,
                model_version=args.model,
                chunk_duration=args.chunk_duration,
                overwrite=args.overwrite,
            )

        except Exception as error:
            print("\nNODE 01 FAILED")
            print(f"Error: {error}")
            return 1

        if transcription_result["errors"] > 0:
            print("\nWARNING: Some files failed during transcription.")

    else:
        print("\n[1/4] NODE 01: SKIPPED")
        print("[INFO] Using existing Node 01 results.")

    # ========================================================
    # NODE 02: DIARIZATION
    # ========================================================

    if not args.no_diarization:

        print("\n[2/4] NODE 02: SPEAKER DIARIZATION")

        try:
            diarization_result = run_diarization(
                input_dir=NODE_01_OUTPUT_DIR,
                output_dir=NODE_02_OUTPUT_DIR,
                hf_token=os.environ.get("HF_TOKEN"),
                device=args.device,
                num_speakers=args.num_speakers,
                min_speakers=args.min_speakers,
                max_speakers=args.max_speakers,
                overwrite=args.overwrite,
            )

        except Exception as error:
            print("\nNODE 02 FAILED")
            print(f"Error: {error}")
            return 1

    else:
        print("\n[2/4] NODE 02: SKIPPED")
        print("[INFO] Speaker diarization is disabled.")

    # ========================================================
    # NODE 03: WORD-LEVEL TIMESTAMPS
    # ========================================================

    print("\n[3/4] NODE 03: WORD-LEVEL TIMESTAMPS")

    # If diarization is disabled, pass None.
    # Node 03 must then skip speaker assignment.

    diarization_input_dir = (
        None
        if args.no_diarization
        else NODE_02_OUTPUT_DIR
    )

    try:
        timestamps_result = run_word_timestamps(
            input_dir=NODE_01_OUTPUT_DIR,
            diarization_dir=diarization_input_dir,
            output_dir=NODE_03_OUTPUT_DIR,
            model_version=args.model,
            overwrite=args.overwrite,
        )

    except Exception as error:
        print("\nNODE 03 FAILED")
        print(f"Error: {error}")
        return 1

    # ========================================================
    # NODE 04: FOREIGN CONTENT EXTRACTION + ALIGNMENT
    # ========================================================

    if not args.skip_foreign_content:

        print("\n[4/4] NODE 04: FOREIGN CONTENT EXTRACTION")

        print(f"[INFO] Provider: {args.foreign_provider}")
        print(f"[INFO] Model: {args.foreign_model}")
        print(f"[INFO] Temperature: {args.foreign_temperature}")

        try:
            foreign_content_result = run_foreign_content(
                input_dir=NODE_03_OUTPUT_DIR,
                output_dir=NODE_04_OUTPUT_DIR,
                provider=args.foreign_provider,
                model=args.foreign_model,
                temperature=args.foreign_temperature,
                overwrite=args.overwrite,
            )

        except Exception as error:
            print("\nNODE 04 FAILED")
            print(f"Error: {error}")
            return 1

    else:
        print("\n[4/4] NODE 04: SKIPPED")
        print("[INFO] Foreign content extraction is disabled.")

    # ========================================================
    # PIPELINE SUMMARY
    # ========================================================

    print("\n")
    print("#" * 65)
    print("PIPELINE SUMMARY")
    print("#" * 65)

    print(f"Transcription output:      {NODE_01_OUTPUT_DIR}")

    if args.no_diarization:
        print("Diarization output:        DISABLED")
    else:
        print(f"Diarization output:        {NODE_02_OUTPUT_DIR}")

    print(f"Timestamps output:         {NODE_03_OUTPUT_DIR}")

    if args.skip_foreign_content:
        print("Foreign content output:    DISABLED")
    else:
        print(f"Foreign content output:    {NODE_04_OUTPUT_DIR}")

    # --------------------------------------------------------
    # NODE 01
    # --------------------------------------------------------

    print("\nNODE 01:")

    if transcription_result is not None:
        print(f"  Success: {transcription_result['success']}")
        print(f"  Errors:  {transcription_result['errors']}")
        print(f"  Skipped: {transcription_result['skipped']}")
    else:
        print("  Status:  SKIPPED")

    # --------------------------------------------------------
    # NODE 02
    # --------------------------------------------------------

    print("\nNODE 02:")

    if diarization_result is not None:
        print(f"  Success: {diarization_result['success']}")
        print(f"  Errors:  {diarization_result['errors']}")
        print(f"  Skipped: {diarization_result['skipped']}")
    else:
        print("  Status:  DISABLED")

    # --------------------------------------------------------
    # NODE 03
    # --------------------------------------------------------

    print("\nNODE 03:")

    if timestamps_result is not None:
        print(f"  Success: {timestamps_result['success']}")
        print(f"  Errors:  {timestamps_result['errors']}")
        print(f"  Skipped: {timestamps_result['skipped']}")

    # --------------------------------------------------------
    # NODE 04
    # --------------------------------------------------------

    print("\nNODE 04:")

    if foreign_content_result is not None:
        print(f"  Total:              {foreign_content_result['total']}")
        print(f"  Success:            {foreign_content_result['success']}")
        print(f"  No foreign content: {foreign_content_result['no_foreign_content']}")
        print(f"  Skipped:            {foreign_content_result['skipped']}")
        print(f"  Failed:             {foreign_content_result['failed']}")
    else:
        print("  Status:  DISABLED")

    # ========================================================
    # EXIT STATUS
    # ========================================================

    errors = 0

    if transcription_result is not None:
        errors += transcription_result["errors"]

    if diarization_result is not None:
        errors += diarization_result["errors"]

    if timestamps_result is not None:
        errors += timestamps_result["errors"]

    if foreign_content_result is not None:
        errors += foreign_content_result["failed"]

    print("\n" + "#" * 65)

    if errors == 0:
        print("PIPELINE FINISHED SUCCESSFULLY")
    else:
        print(f"PIPELINE FINISHED WITH {errors} ERRORS")

    print("#" * 65)

    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())


# ============================================================
# EXAMPLES
# ============================================================

# Full pipeline:
#
# python main.py \
#     --input-dir ./data/pool1 \
#     --device cuda \
#     --model v4_rnnt \
#     --chunk-duration 20
#
#
# Full pipeline without diarization:
#
# python main.py \
#     --input-dir ./data/pool1 \
#     --model v4_rnnt \
#     --chunk-duration 20 \
#     --no-diarization
#
#
# Run only Nodes 02-04 using existing Node 01 results:
#
# python main.py \
#     --skip-transcription
#
#
# Run only Node 03 and Node 04 without diarization,
# using existing Node 01 results:
#
# python main.py \
#     --skip-transcription \
#     --no-diarization
#
#
# Run pipeline without Node 04:
#
# python main.py \
#     --skip-foreign-content
#
#
# Full pipeline with custom LLM settings:
#
# python main.py \
#     --foreign-provider sigma \
#     --foreign-model GigaChat-4-708B-A41B \
#     --foreign-temperature 0.1
#
#
# Reprocess all existing results:
#
# python main.py \
#     --overwrite
