FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1

# sistem bağımlılıkları (isteğe bağlı hızlandırıcılar)
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && pip cache purge

COPY . /app/fl
ENV PYTHONPATH=/app

# default: server (compose komutu ile client çalıştıracağız)
CMD ["python", "-m", "fl.server"]
