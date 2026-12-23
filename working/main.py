# main.py

import argparse
import sys

from nodes.node_01_transcription import run_transcription


# ============================================================
# PIPELINE CONFIGURATION
# ============================================================

DEFAULT_INPUT_DIR = "./data/pool1"
DEFAULT_OUTPUT_DIR = "./results/node_01"

DEFAULT_MODEL = "v4_rnnt"
DEFAULT_CHUNK_DURATION = 20


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Audio processing pipeline"
    )

    parser.add_argument(
        "--input-dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help="Directory with source audio files",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for processing results",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="GigaAM model version",
    )

    parser.add_argument(
        "--chunk-duration",
        type=int,
        default=DEFAULT_CHUNK_DURATION,
        help="Target chunk duration in seconds",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess files even if results already exist",
    )

    args = parser.parse_args()

    print("\n")
    print("#" * 65)
    print("AUDIO PROCESSING PIPELINE")
    print("#" * 65)

    # ========================================================
    # NODE 01: TRANSCRIPTION
    # ========================================================

    print("\n[1/7] NODE 01: AUDIO TRANSCRIPTION")

    try:

        transcription_result = run_transcription(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            model_version=args.model,
            chunk_duration=args.chunk_duration,
            overwrite=args.overwrite,
        )

    except Exception as error:

        print("\nPIPELINE FAILED")
        print(f"Error: {error}")

        return 1

    print("\nNODE 01 COMPLETED")

    # ========================================================
    # FUTURE NODES
    # ========================================================

    # NODE 02: DIARIZATION
    # from nodes.node_02_diarization import run_diarization
    #
    # NODE 03: TIMESTAMPS
    # from nodes.node_03_timestamps import run_timestamps
    #
    # NODE 04: FOREIGN LANGUAGE DETECTION
    # from nodes.node_04_foreign_detection import run_foreign_detection
    #
    # NODE 05: FOREIGN INTERVALS
    # from nodes.node_05_foreign_intervals import run_foreign_intervals
    #
    # NODE 06: FOREIGN CONTENT REMOVAL
    # from nodes.node_06_text_filtering import run_text_filtering
    #
    # NODE 07: SPECIAL TAGGING
    # from nodes.node_07_special_tagging import run_special_tagging

    # ========================================================
    # PIPELINE SUMMARY
    # ========================================================

    print("\n")
    print("#" * 65)
    print("PIPELINE SUMMARY")
    print("#" * 65)

    print(
        f"Transcription success: "
        f"{transcription_result['success']}"
    )

    print(
        f"Transcription errors: "
        f"{transcription_result['errors']}"
    )

    print(
        f"Skipped: "
        f"{transcription_result['skipped']}"
    )

    print("\nPipeline finished.")

    return (
        0
        if transcription_result["errors"] == 0
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())


# python main.py \
#     --input-dir ./asr_pipe/data/pool1 \
#     --output-dir ./results/node_01 \
#     --model v4_rnnt \
#     --chunk-duration 20