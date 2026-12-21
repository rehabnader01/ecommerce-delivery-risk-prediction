# Running DeliverIQ with Docker

One image, everything inside it: the FastAPI scoring service, the trained model and the Streamlit dashboard. Nothing has to be downloaded, mounted or configured before it runs.

## Build and run

```bash
docker build -t deliveriq .
docker run -p 7860:7860 deliveriq
```

Open <http://localhost:7860>. The container log prints three lines in this order:

```
[start] scoring API on http://127.0.0.1:8000
[start] API healthy after N attempt(s)
[start] Streamlit on 0.0.0.0:7860
```

`API healthy` means the model loaded and the service is answering. The dashboard shows the same thing under the title, as `API ready · model: … · threshold: …`.

To use a different host port:

```bash
docker run -p 9000:7860 deliveriq
```

## What is in the image

| Path | What it is |
| :--- | :--- |
| `app.py`, `schemas.py` | The FastAPI service and its request models |
| `streamlit_app.py` | The dashboard |
| `models/` | The trained pipeline and its metadata |
| `analysis_sample.csv` | The orders the analysis tab charts |
| `templates/` | The HTML form the API serves at `/` |
| `start.sh` | Starts the API, waits for `/health`, then starts Streamlit |

The image runs as a non-root user, and it carries a `HEALTHCHECK` that calls `/health`, so `docker ps` shows `healthy` once the model is ready. `data/`, `notebooks/`, `reports/` and `tests/` are not in the image; the model is already trained and committed.

## Sharing the image

A built image can be pushed to any registry, and then anyone can run it without the repository:

```bash
docker tag deliveriq <your-dockerhub-user>/deliveriq:latest
docker push <your-dockerhub-user>/deliveriq:latest
```

```bash
docker run -p 7860:7860 <your-dockerhub-user>/deliveriq:latest
```

## If something goes wrong

| What you see | What it means | Fix |
| :--- | :--- | :--- |
| `Missing model file` in the log | `models/` did not reach the image | build from the repository root, not from a subfolder |
| `[start] the API exited before it became healthy` | the API crashed while loading the model | read the uvicorn lines just above it |
| `port is already allocated` | something else uses 7860 | publish another host port, as above |
| The page opens but says the API is unreachable | the API process died | `docker logs <container>` |
| The build fails while installing dependencies | no network, or a package version was withdrawn | rebuild; the requirements use ranges, not exact pins |
