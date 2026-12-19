FROM python:3.10-slim

WORKDIR /app

COPY docker/requirements-docker.txt .

RUN pip install --no-cache-dir -r requirements-docker.txt

COPY source_code/ .

CMD ["python", "run_pdf.py"]