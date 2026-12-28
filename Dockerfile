FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml app.py ./
COPY src ./src
COPY reports ./reports
RUN pip install --no-cache-dir ".[demo]" && useradd --create-home app
USER app
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
