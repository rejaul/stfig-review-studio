FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .
COPY . .
RUN python scripts/fetch_project3_data.py --offline-demo
EXPOSE 8000 8501
CMD ["uvicorn", "stfig_studio.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
