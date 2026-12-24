
# main.py

import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()

from nodes.node_01_transcription import run_transcription
from nodes.node_02_diarization import run_diarization
from nodes.node_03_word_timestamps import run_word_timestamps


# ============================================================
# PIPELINE CONFIGURATION
# ============================================================

DEFAULT_INPUT_DIR = "./data/pool1"

NODE_01_OUTPUT_DIR = "./results/node_01"
NODE_02_OUTPUT_DIR = "./results/node_02"
NODE_03_OUTPUT_DIR = "./results/node_03"

DEFAULT_ASR_MODEL = "v4_rnnt"
DEFAULT_CHUNK_DURATION = 20

DEFAULT_DEVICE = "cuda"


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Audio processing pipeline"
    )

    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        help="Directory with source audio files",
    )

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=DEFAULT_DEVICE,
        help="Device for Pyannote diarization",
    )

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
        "--overwrite",
        action="store_true",
        help="Reprocess existing results",
    )

    parser.add_argument(
        "--skip-transcription",
        action="store_true",
        help="Skip Node 01 and run subsequent nodes",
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

    args = parser.parse_args()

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

    # ========================================================
    # NODE 01: TRANSCRIPTION
    # ========================================================

    if not args.skip_transcription:

        print("\n[1/3] NODE 01: AUDIO TRANSCRIPTION")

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
        print("\nNODE 01: SKIPPED")

    # ========================================================
    # NODE 02: DIARIZATION
    # ========================================================

    if not args.no_diarization:

        print("\n[2/3] NODE 02: SPEAKER DIARIZATION")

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
        print("\n[2/3] NODE 02: SKIPPED")
        print("[INFO] Speaker diarization is disabled.")

    # ========================================================
    # NODE 03: WORD-LEVEL TIMESTAMPS
    # ========================================================

    print("\n[3/3] NODE 03: WORD-LEVEL TIMESTAMPS")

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
    # FUTURE NODES
    # ========================================================

    # NODE 04: FOREIGN LANGUAGE DETECTION
    # from nodes.node_04_foreign_detection import run_foreign_detection

    # NODE 05: FOREIGN INTERVALS
    # from nodes.node_05_foreign_intervals import run_foreign_intervals

    # NODE 06: FOREIGN CONTENT REMOVAL
    # from nodes.node_06_text_filtering import run_text_filtering

    # NODE 07: SPECIAL TAGGING
    # from nodes.node_07_special_tagging import run_special_tagging

    # ========================================================
    # PIPELINE SUMMARY
    # ========================================================

    print("\n")
    print("#" * 65)
    print("PIPELINE SUMMARY")
    print("#" * 65)

    print(f"Transcription output: {NODE_01_OUTPUT_DIR}")

    if args.no_diarization:
        print("Diarization output:   DISABLED")
    else:
        print(f"Diarization output:   {NODE_02_OUTPUT_DIR}")

    print(f"Timestamps output:    {NODE_03_OUTPUT_DIR}")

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
    print(f"  Success: {timestamps_result['success']}")
    print(f"  Errors:  {timestamps_result['errors']}")
    print(f"  Skipped: {timestamps_result['skipped']}")

    print("\nPipeline finished.")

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

    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())


# python main.py \
#     --input-dir ./asr_pipe/data/pool1 \
#     --device cuda \
#     --model v4_rnnt \
#     --chunk-duration 20


# python main.py \
#     --input-dir ./data/pool1 \
#     --model v4_rnnt \
#     --chunk-duration 20 \
#     --no-diarization \
#     --overwrite