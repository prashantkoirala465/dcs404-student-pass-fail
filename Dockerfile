FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt pytest.ini ./
RUN pip install --no-cache-dir -r requirements.txt

COPY scripts/ scripts/
COPY data/ data/
COPY src/ src/
COPY app/ app/
COPY tests/ tests/

# Uses frozen data/raw/student_performance.csv if present (offline-safe)
RUN python scripts/download_data.py && python src/train.py

EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
