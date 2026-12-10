FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn httpx

COPY . .

CMD ["python", "-m", "src.cli", "eval"]
