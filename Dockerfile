FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m app
COPY . .
RUN mkdir -p /data && chown app:app /data
USER app
ENV DOCUMENT_DATA=/data
EXPOSE 8787
CMD ["uvicorn", "document_assistant.api:app", "--host", "0.0.0.0", "--port", "8787"]
