FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

WORKDIR /app

COPY ocr_service/requirements.txt ./ocr_service/requirements.txt
RUN pip install --no-cache-dir -r ocr_service/requirements.txt

COPY augmentations.py ./augmentations.py
COPY model.py ./model.py
COPY predict.py ./predict.py
COPY qwen_lora/eval_qwen.py ./qwen_lora/eval_qwen.py
COPY ocr_service/keras_worker.py ./ocr_service/keras_worker.py
COPY ocr_service/qwen_worker.py ./ocr_service/qwen_worker.py
COPY ocr_service/main.py ./ocr_service/main.py

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/data/hf_cache \
    KERAS_BACKEND=torch \
    KERAS_HOME=/app/.keras_home \
    OCR_BACKEND=qwen \
    OCR_WORKERS=1

EXPOSE 8001

CMD ["sh", "-c", "uvicorn ocr_service.main:app --host 0.0.0.0 --port 8001 --workers ${OCR_WORKERS:-1}"]
