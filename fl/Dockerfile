FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1

# Upgrade pip first for better performance
RUN pip install --upgrade pip

# Copy requirements first to leverage Docker layer caching
COPY fl/requirements.txt /app/requirements.txt

# Install Python dependencies with CPU-only PyTorch from PyTorch index
# Using --no-cache-dir to reduce image size
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r /app/requirements.txt

# Copy FL code and training code
COPY fl /app/fl
COPY src /app/src

ENV PYTHONPATH=/app

# Default command: start FL server
CMD ["python", "-m", "fl.server"]
