FROM python:3.11-slim

# System dependencies for OpenCV and PyTorch
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app source
COPY app.py chatbot.py paciente.py gradcam.py model_arch.py mri_quality.py ./
COPY img/ ./img/
COPY training/ ./training/

# Active research model checkpoints (ReMind v0.3/v0.4) — the app's
# inference path loads these via training.models/training.train, not the
# legacy models/alz_CNN.pt checkpoint (kept in the source repo, outside
# this image, for reproducibility of the original notebook only).
COPY runs/D/model.pt ./runs/D/model.pt
COPY runs/E5C/model.pt ./runs/E5C/model.pt

# Streamlit config — disable telemetry and set port
RUN mkdir -p .streamlit && printf '\
[server]\n\
port = 8501\n\
address = "0.0.0.0"\n\
headless = true\n\
enableCORS = false\n\
enableXsrfProtection = false\n\
\n\
[browser]\n\
gatherUsageStats = false\n\
' > .streamlit/config.toml

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py"]
