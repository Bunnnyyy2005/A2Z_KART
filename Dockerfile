FROM python:3.13-slim
WORKDIR /kart
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY *.py index.html charts.js ./
COPY models/base models/base
COPY models/lora models/lora
COPY models/search models/search
COPY report.json .
COPY models/vosk-model-small-en-us-0.15 models/vosk-model-small-en-us-0.15
ENV HTTPS_ONLY=1
EXPOSE 8000
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
