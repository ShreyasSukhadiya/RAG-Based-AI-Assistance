"""
Create JSON chunks from audio files using Whisper transcription.

This script transcribes each file in `audios/`, slices the transcription
into segments, and saves the annotated result to `jsons/`.
"""

import json
import os
import whisper


def main():
    model = whisper.load_model("tiny")
    audio_folder = "audios"
    output_folder = "jsons"
    os.makedirs(output_folder, exist_ok=True)

    for filename in sorted(os.listdir(audio_folder)):
        if not filename.lower().endswith((".mp3", ".wav", ".m4a", ".flac")):
            continue

        input_path = os.path.join(audio_folder, filename)
        print(f"Transcribing {filename}...")
        result = model.transcribe(
            audio=input_path,
            language="en",
            word_timestamps=False,
        )

        file_id = os.path.splitext(filename)[0]
        chunks = []
        for segment in result.get("segments", []):
            chunks.append({
                "id": file_id,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"],
            })

        chunks_with_metadata = {
            "chunks": chunks,
            "text": result.get("text", ""),
        }

        output_path = os.path.join(output_folder, f"{filename}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks_with_metadata, f, indent=2, ensure_ascii=False)

        print(f"Saved transcription to {output_path}")


if __name__ == "__main__":
    main()
