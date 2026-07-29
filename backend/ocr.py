"""
Day 4: OCR fallback for scanned PDFs and image-based documents that
PyPDF can't extract text from directly.

Kept as its own module, same reasoning as llm.py -- this is the one
place that would change if you swapped EasyOCR for Tesseract or a cloud
OCR service later. ingestion.py doesn't need to know which OCR engine
is used, only that extract_text_with_ocr() returns text.
"""

from pathlib import Path

import numpy as np
from pdf2image import convert_from_path
from PIL import Image

_reader = None


def get_reader():
    """
    Lazy singleton -- EasyOCR loads model weights into memory (and
    downloads them on first use, similar to the Ollama model pull).
    We don't want that cost paid at import time for every request that
    doesn't need OCR at all, only the first time OCR is actually used.
    """
    global _reader
    if _reader is None:
        import easyocr

        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


def extract_text_with_ocr(file_path: str) -> str:
    """
    Extracts text from a PDF or image file using OCR.
    Returns all pages' text joined together, same shape as PyPDF's output
    so ingestion.py's downstream chunking code doesn't need to change.
    """
    suffix = Path(file_path).suffix.lower()
    reader = get_reader()

    if suffix == ".pdf":
        images = convert_from_path(file_path)
        page_texts = []
        for image in images:
            image_array = np.array(image)
            results = reader.readtext(
                image_array, detail=0
            )  # detail=0 -> just text strings
            page_texts.append(" ".join(results))
        return "\n\n".join(page_texts)

    image = Image.open(file_path).convert("RGB")
    image_array = np.array(image)
    results = reader.readtext(image_array, detail=0)
    return " ".join(results)
