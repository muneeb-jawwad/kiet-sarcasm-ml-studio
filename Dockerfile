FROM python:3.11-slim

WORKDIR /app

# Create non-root user expected by Hugging Face Spaces
RUN useradd -m -u 1000 user

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["uvicorn", "ml_module.predict:app", "--host", "0.0.0.0", "--port", "7860"]
