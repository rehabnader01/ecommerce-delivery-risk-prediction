# DeliverIQ: one image, the whole project.
#
#   docker build -t deliveriq .
#   docker run -p 7860:7860 deliveriq
#
# The image runs two processes in one container:
#   uvicorn   127.0.0.1:8000   the FastAPI scoring service, internal only
#   streamlit 0.0.0.0:7860     the dashboard, the port this image publishes
#
# start.sh starts the API first, waits until it answers /health, then starts
# Streamlit, and stops the container if either process dies. The trained model
# is inside the image, so nothing has to be downloaded or mounted to run it.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/app

# Non-root: nothing the running container does can write to the image.
RUN useradd --create-home --uid 1000 --user-group app

WORKDIR /app

# Dependencies first, so a code change does not reinstall them.
COPY requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

# Only the files the two services read. Everything else in the repo (data,
# notebooks, tests, reports) stays out of the image.
COPY --chown=app:app app.py schemas.py streamlit_app.py analysis_sample.csv start.sh ./
COPY --chown=app:app templates ./templates
COPY --chown=app:app .streamlit ./.streamlit
COPY --chown=app:app models ./models

# Windows checkouts and editors can leave CRLF line endings or drop the exec
# bit on a .sh file. Both would break the entrypoint, so normalise it here.
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

USER app

EXPOSE 7860

# The container is healthy only when the scoring service answers, which also
# means the model loaded. Streamlit is a client of that service.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["bash", "start.sh"]
