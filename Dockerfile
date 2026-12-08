FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# xgboost needs the OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# The app loads models from artifacts/v2 relative to the working directory
COPY app/ ./app/
COPY artifacts/ ./artifacts/
# Base dark theme + gold accent for the widgets
COPY .streamlit/ ./.streamlit/

EXPOSE 8501

HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/streamlit_app_all_problems.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
