#!/usr/bin/env -S uv run
# /// script
# dependencies = ["av", "requests"]
# ///

import json
import sys
import tempfile
from pathlib import Path

import av
import requests


KNOWN_PARAMS = {"audio"}

SUPPORTED_EXTENSIONS = {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm"}


def convert_to_wav(input_path: Path, output_path: Path) -> None:
    """Convert an audio file to WAV using PyAV.

    PyAV bundles its own FFmpeg libraries, so no system FFmpeg is required.
    We decode all audio frames from the input and re-encode them as 16-bit
    PCM WAV, preserving the original sample rate and channel layout without
    any resampling.
    """
    input_container = av.open(str(input_path))
    output_container = av.open(str(output_path), mode="w", format="wav")
    input_stream = input_container.streams.audio[0]
    output_stream = output_container.add_stream("pcm_s16le", rate=input_stream.rate)
    output_stream.layout = input_stream.layout
    for frame in input_container.decode(audio=0):
        for packet in output_stream.encode(frame):
            output_container.mux(packet)
    for packet in output_stream.encode():
        output_container.mux(packet)
    output_container.close()
    input_container.close()


def main() -> None:
    """Call the OpenAI transcription API and return the transcribed text."""
    params = json.load(sys.stdin)
    unknown = set(params) - KNOWN_PARAMS
    if unknown:
        print(f"Unknown parameters: {', '.join(sorted(unknown))}", file=sys.stderr)
        sys.exit(1)

    if "audio" not in params:
        print("Missing required parameter: audio", file=sys.stderr)
        sys.exit(1)

    config = json.loads(Path("../config.json").read_text())
    api_key = config["api_key"]
    stt_model = config.get("stt_model", "gpt-4o-transcribe")

    # The converted file is scratch data, so it goes in a private temporary
    # directory. Anything in the plugin's output directory is sent back to the
    # agent as a result file.
    with tempfile.TemporaryDirectory() as scratch_directory:
        audio_path = Path(params["audio"])
        if audio_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            converted_path = Path(scratch_directory) / "converted.wav"
            convert_to_wav(audio_path, converted_path)
            audio_path = converted_path

        with open(audio_path, "rb") as audio_file:
            response = requests.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": audio_file},
                data={"model": stt_model},
            )

    if not response.ok:
        print(
            f"OpenAI STT API error {response.status_code}: {response.text}",
            file=sys.stderr,
        )
        sys.exit(1)

    json.dump({"text": response.json()["text"]}, sys.stdout)


main()
