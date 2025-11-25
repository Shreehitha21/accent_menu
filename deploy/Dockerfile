FROM python:3.10-slim

WORKDIR /app

# Install system dependencies for audio (libsndfile)
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Expose Streamlit port
EXPOSE 8501

# Run App
CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0"]