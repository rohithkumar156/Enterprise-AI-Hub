FROM python:3.11-slim

WORKDIR /app

# poppler-utils: required by pdf2image to rasterize PDF pages into images
# libgl1 / libglib2.0-0: required by opencv (a dependency of EasyOCR) --
# without these, EasyOCR fails at import time with a cryptic libGL error,
# not an obvious "missing package" message.
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY ui/ ./ui/
COPY start.sh .
RUN chmod +x start.sh

EXPOSE 8000 8501

CMD ["./start.sh"]