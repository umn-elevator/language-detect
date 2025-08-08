# CPU-only, small image
FROM python:3.11-slim

# ffmpeg for segmenting; build deps minimal
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
 && rm -rf /var/lib/apt/lists/*

# Torch (CPU wheels) + Whisper
# Pin torch to a CPU build to avoid pulling CUDA
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch \
 && pip install --no-cache-dir openai-whisper

# (Optional) If you *also* want whisperx available inside the container:
# RUN pip install --no-cache-dir whisperx

# Add script
WORKDIR /app
COPY detect_lang.py /app/detect_lang.py
RUN chmod +x /app/detect_lang.py

# Default model size can be overridden at runtime: -e WHISPER_MODEL=base
ENV WHISPER_MODEL=small

# Pre-download Whisper models during build to avoid download at runtime
# This downloads the default model (small) and optionally others
RUN python -c "import whisper; whisper.load_model('small')" && \
    python -c "import whisper; whisper.load_model('base')" && \
    python -c "import whisper; whisper.load_model('tiny')"

# Optional: Download larger models if you expect to use them
# RUN python -c "import whisper; whisper.load_model('medium')"
# RUN python -c "import whisper; whisper.load_model('large')"

ENTRYPOINT ["python", "/app/detect_lang.py"]

