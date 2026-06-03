"""
Configuration file for RAG-based AI Assistant.

Centralized settings for API keys, model names, and file paths.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ===== GEMINI API CONFIGURATION =====
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")

# ===== OLLAMA CONFIGURATION =====
OLLAMA_ENDPOINT = os.getenv("OLLAMA_ENDPOINT", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")

# ===== DATA PATHS =====
AUDIO_FOLDER = os.getenv("AUDIO_FOLDER", "audios")
JSON_FOLDER = os.getenv("JSON_FOLDER", "jsons")
CHUNKS_FILE = os.getenv("CHUNKS_FILE", "chunks.joblib")
SUBTITLES_FILE = "subtitles.json"

# ===== RAG PARAMETERS =====
TOP_K_CHUNKS = 5  # Number of top similar chunks to retrieve
SIMILARITY_THRESHOLD = 0.3  # Minimum similarity score

# ===== WHISPER CONFIGURATION =====
WHISPER_MODEL = "tiny"  # Options: tiny, small, medium, large
WHISPER_LANGUAGE = "en"

# Validation
if not GEMINI_API_KEY:
    print("WARNING: GEMINI_API_KEY is not set. Please configure it in .env file.")
