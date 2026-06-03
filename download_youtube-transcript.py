"""
Download a YouTube transcript and save it to JSON.

This script uses `youtube-transcript-api` to fetch the English transcript for a
single video and writes the raw transcript data to `subtitles.json`.
"""

import json
from youtube_transcript_api import YouTubeTranscriptApi


def main():
    video_id = "c2wafIzuvlI"
    transcript_api = YouTubeTranscriptApi()

    print(f"Fetching transcript for {video_id}...")
    fetched = transcript_api.fetch(video_id, languages=["en"])
    raw_data = fetched.to_raw_data()

    output_path = "subtitles.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(raw_data, f, indent=4, ensure_ascii=False)

    print(f"Saved transcript to {output_path}")


if __name__ == "__main__":
    main()
