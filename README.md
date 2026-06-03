# RAG-Based AI Assistant

A Retrieval-Augmented Generation (RAG) system designed to answer questions about physics course content from video transcripts. The system uses embeddings to retrieve relevant video segments and leverages Google Gemini 2.5 Flash to generate contextual answers with timestamps and video references.

## Overview

This project implements a RAG pipeline that:
1. **Transcribes** audio/video content using OpenAI Whisper
2. **Chunks** transcriptions into manageable segments
3. **Embeds** chunks using local Ollama (bge-m3 model)
4. **Retrieves** relevant chunks based on query similarity
5. **Generates** answers using Google Gemini 2.5 Flash with video timestamps

## Project Structure

```
RAG-Based-AI-Assistant/
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── .env.example                       # Environment variables template
├── config.py                          # Configuration management
├── create_chunks.py                   # Whisper transcription → JSON chunks
├── download_youtube_transcript.py     # YouTube transcript downloader
├── build_embeddings.py                # Embedding generation (Ollama)
├── rag_inference.py                   # Main RAG query interface
├── test_api.py                        # Gemini API test utility
├── data/
│   ├── audios/                        # Input audio files
│   ├── jsons/                         # Transcribed chunks (JSON)
│   └── chunks.joblib                  # Indexed embeddings (DataFrame)
└── docs/
    └── setup.md                       # Detailed setup instructions
```

## Features

- **Multi-format transcription**: Supports MP3, WAV, M4A, FLAC audio files
- **Intelligent chunking**: Segments transcriptions with metadata (timestamps, IDs)
- **Fast retrieval**: Cosine similarity search across embeddings
- **Context-aware responses**: Answers include video timestamps and references
- **Course-specific**: Designed for physics education with domain-focused prompts

## Setup

### Prerequisites

- Python 3.9+
- [Ollama](https://ollama.ai/) running locally with `bge-m3` model
- Google Gemini API key

### Installation

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd RAG-Based-AI-Assistant
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env and add your GEMINI_API_KEY
   ```

4. **Start Ollama**
   ```bash
   ollama pull bge-m3
   ollama serve
   ```

5. **Prepare data folders**
   ```bash
   mkdir -p data/audios data/jsons
   ```

## Usage

### 1. Transcribe Audio Files

Place audio files in `data/audios/` and run:
```bash
python create_chunks.py
```

**Output**: JSON files in `data/jsons/` with transcription segments

### 2. Download YouTube Transcripts

```bash
python download_youtube_transcript.py
```

Edit the `video_id` in the script to target specific videos.

**Output**: `subtitles.json` with transcript data

### 3. Build Embeddings

```bash
python build_embeddings.py
```

**Output**: `data/chunks.joblib` (serialized DataFrame with embeddings)

### 4. Query the RAG System

```bash
python rag_inference.py
```

Enter your question when prompted:
```
Enter your query: How does Newton's first law relate to the videos?
```

**Output**: Gemini-generated answer with video timestamps and references

## Configuration

Edit `config.py` or `.env` to customize:

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | — | Google Gemini API key (required) |
| `LLM_MODEL` | `gemini-2.5-flash` | Language model to use |
| `OLLAMA_ENDPOINT` | `http://localhost:11434` | Ollama server endpoint |
| `EMBEDDING_MODEL` | `bge-m3` | Embedding model |
| `TOP_K_CHUNKS` | `5` | Number of chunks to retrieve |
| `WHISPER_MODEL` | `tiny` | Whisper model size |

## Known Limitations

- Transcriptions may not be 100% accurate due to:
  - Low-quality Whisper models (`tiny` size)
  - Third-party conversion tools
  - Audio quality issues
- Chunk grouping is manual; consider using Gemini to auto-group similar chunks
- No duplicate detection in embeddings
- Hardcoded physics/education prompt in `rag_inference.py`

## Future Improvements

- [ ] Implement chunk auto-grouping using Gemini
- [ ] Add API endpoint wrapper for HTTP requests
- [ ] Support batching multiple queries
- [ ] Add persistent storage for query history
- [ ] Implement re-ranking with Gemini for better chunk selection
- [ ] Support multiple languages

## Dependencies

- **openai-whisper**: Audio transcription
- **youtube-transcript-api**: YouTube transcript fetching
- **google-generativeai**: Gemini API client
- **ollama**: Local embedding generation
- **scikit-learn**: Cosine similarity computation
- **pandas**: Data frame operations
- **joblib**: Serialization

## Testing

Test the Gemini API setup:
```bash
python test_api.py
```

## Contributing

Document any changes to:
- Data formats (chunk JSON structure, embedding format)
- Configuration parameters
- Prompt templates
- Dependencies

## Author

Created as a physics course support system using RAG techniques.

## License

MIT (adjust as needed)
