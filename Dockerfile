FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 LOKY_MAX_CPU_COUNT=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
RUN useradd -m -u 1000 app
WORKDIR /app
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch && pip install -r requirements.txt
COPY --chown=app:app . .
RUN mkdir -p data models indexes reports && chown -R app:app /app
USER app
EXPOSE 7860
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.port=7860","--server.headless=true","--browser.gatherUsageStats=false"]
