# DeliverIQ on a Hugging Face Space (Docker SDK).
#
# One image, two processes:
#   uvicorn   127.0.0.1:8000   the FastAPI scoring service, internal only
#   streamlit 0.0.0.0:7860     the front end, the port the Space publishes
#
# start.sh starts the API first, waits until it answers /health, then starts
# Streamlit, and stops the container if either process dies.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/app

# Non-root: nothing the running Space does can write to the image.
RUN useradd --create-home --uid 1000 --user-group app

WORKDIR /app

# Dependencies first, so a code change does not reinstall them.
COPY requirements-deploy.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Everything else in the folder: app.py, schemas.py, streamlit_app.py, start.sh
# and models/. .dockerignore keeps data, notebooks and virtualenvs out.
COPY --chown=app:app . .

# Windows checkouts and editors can leave CRLF line endings or drop the exec
# bit on a .sh file. Both would break the entrypoint, so normalise it here.
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

USER app

EXPOSE 7860

CMD ["bash", "start.sh"]
