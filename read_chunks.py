"""
Build chunk embeddings from JSON transcripts and save them as a DataFrame.

This script reads transcript chunks from `jsons/`, computes embeddings using a
local Ollama endpoint, and writes the chunk table to `chunks.joblib`.
"""

import json
import os
import joblib
import requests
import pandas as pd


def create_embedding(text_list):
    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text_list,
        },
    )
    response.raise_for_status()
    return response.json()["embeddings"]

def main():
    records = []
    chunk_id = 0
    json_folder = "jsons"

    for json_file in sorted(os.listdir(json_folder)):
        if not json_file.endswith(".json"):
            continue

        path = os.path.join(json_folder, json_file)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        print(f"Loading chunks from {json_file}...")
        chunk_texts = [chunk.get("text", "") for chunk in data.get("chunks", [])]
        if not chunk_texts:
            continue

        embeddings = create_embedding(chunk_texts)
        for idx, chunk in enumerate(data.get("chunks", [])):
            chunk["id"] = chunk_id
            chunk["embedding"] = embeddings[idx]
            records.append(chunk)
            chunk_id += 1

    df = pd.DataFrame.from_records(records)
    joblib.dump(df, "chunks.joblib")
    print(f"Saved {len(df)} chunk records to chunks.joblib")


if __name__ == "__main__":
    main()