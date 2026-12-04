FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt pyproject.toml ./
COPY src ./src
COPY app ./app
COPY data ./data
COPY reports ./reports

RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e . --no-deps

EXPOSE 7860

CMD ["streamlit", "run", "app/dashboard.py", "--server.port=7860", "--server.address=0.0.0.0"]
