# Put DeliverIQ online (Hugging Face Space)

This gives you a public link like `https://yourname-deliveriq.hf.space` that runs
the API and the Streamlit page **together, in one container**. Free, no card, no
domain.

## Why not the "Deploy this app using…" button in Streamlit

That button offers **Streamlit Community Cloud**, which runs *only* the Streamlit
process. `streamlit_app.py` is a client: it holds no model and does no
preprocessing, and it gets every score from the FastAPI service in `app.py`. On
Community Cloud there is no FastAPI process, so the page would load and then show
`Can't reach the scoring API` on every click.

Community Cloud also cannot run two processes in one app, and cannot open a
second port. That is why this guide uses a **Docker Space**, where `start.sh`
starts uvicorn on `127.0.0.1:8000` and Streamlit on `0.0.0.0:7860` inside the
same container.

---

## Before you upload: create `analysis_sample.csv`

The "Data analysis" tab reads `analysis_sample.csv`, a small sample of the
prepared splits. It is not in the repo yet, so generate it now, from the repo
root, in your venv:

```
.\.venv\Scripts\python.exe export_analysis_sample.py
```

It writes `analysis_sample.csv` next to `streamlit_app.py`. If you skip this, the
tab still loads but shows an empty state asking for the file, and the demo loses
half its second tab.

---

## 0. What goes in the upload

These files, with these exact names, in this layout:

```
app.py
schemas.py
streamlit_app.py
analysis_sample.csv          <- generated in the step above
start.sh
Dockerfile
requirements-deploy.txt
README.md
.dockerignore
.streamlit/config.toml       <- the theme; without it the page loses your palette
models/final_pipeline.joblib
models/model_metadata.json
```

**The `.streamlit` folder must go up.** Streamlit reads `.streamlit/config.toml`
from the folder it is started in. Without it the page falls back to the default
purple/grey theme and stops matching your defense deck.

**The `models/` folder must go up.** Both files inside it. Without them the API
refuses to start and the Space crashes.

**Never upload:** `data/`, your notebooks (`*.ipynb`), `.venv/`, `__pycache__/`,
`.git/`. They are large and the app does not use them.

---

## 1. Create the account

1. Go to `huggingface.co` and click **Sign Up**.
2. Confirm the email they send you.

## 2. Create the Space

1. Go to `huggingface.co/new-space`.
2. **Space name:** `DeliverIQ`.
3. **Select the Space SDK:** choose **Docker**, then the **Blank** template.
4. **Hardware:** CPU basic, free.
5. **Visibility:** **Public**, so the link opens without a login.
6. Click **Create Space**.

## 3. Upload the files (browser way)

1. On the Space page open the **Files** tab.
2. **Add file** → **Upload files**.
3. Drag in everything listed in step 0. Drag the **whole `models` folder** and
   the **whole `.streamlit` folder**, not the files loose, so the paths stay
   `models/final_pipeline.joblib` and `.streamlit/config.toml`.
4. Write `first upload` in the message box and click **Commit changes**.

## 3b. Upload the files (git way, if you prefer a terminal)

```
git lfs install
git clone https://huggingface.co/spaces/YOURNAME/DeliverIQ
cd DeliverIQ
:: copy the files from step 0 into this folder
git lfs track "*.joblib"
git add .gitattributes
git add .
git commit -m "Deploy DeliverIQ"
git push
```

When it asks for a password, paste an access token: **Settings** → **Access
Tokens** → **New token** (role **write**). Not your account password.

The `git lfs` lines matter if `final_pipeline.joblib` is bigger than 10 MB.

## 4. Watch the build

1. The Space page shows **Building**. Open **Logs** → **Build**.
2. A good build contains a line like
   `Successfully installed ... scikit-learn-1.10.0 ... streamlit-1.68.0`.
3. Then **Logs** → **Container** should print, in this order:

   ```
   [start] scoring API on http://127.0.0.1:8000
   [start] API healthy after N attempt(s)
   [start] Streamlit on 0.0.0.0:7860
   ```

4. The badge at the top turns to **Running**.

## 5. Confirm it works

1. Open the app: the link at the top of the Space page, or
   `https://YOURNAME-deliveriq.hf.space`.
2. You should see the page in **your** palette (teal accent, near-black text),
   the form, and a line under the title:
   `API ready · model: ... · threshold: ...`. That line means the front end
   reached the API.
3. Click **Score this order**. A result card appears with the risk score and the
   decision.
4. Open the **Data analysis** tab. The charts should draw. If it says the sample
   is missing, `analysis_sample.csv` did not upload.

## 6. If something goes wrong

| What you see | What it means | Fix |
| --- | --- | --- |
| Container log says `Missing model file` | `models/` did not upload | Upload the folder again |
| `[start] the API exited before it became healthy` | the API crashed at startup | read the uvicorn lines just above in Container logs |
| Build fails at `COPY` or `sed` | a file is missing or renamed | compare with the list in step 0 |
| Build fails installing scikit-learn | wrong base image | the Dockerfile's first line must be `FROM python:3.12-slim` |
| Page says `Can't reach the scoring API` | the API process died | Container logs; the Space restarts on its own |
| Page loads but is purple and grey | `.streamlit/config.toml` did not upload | upload the `.streamlit` folder |
| Data analysis tab says the sample is missing | `analysis_sample.csv` did not upload | run the export, then upload it |
| Page loads, no score appears | the API is not answering | check for the `[start] API healthy` line |

## 7. On the day

- Free Spaces go to sleep after about 48 hours with no visitors and wake on the
  next visit, which takes about a minute. Open the link a few minutes before
  your slot.
- No secrets or environment variables are needed. `API_BASE_URL` defaults to
  `http://127.0.0.1:8000`, which is exactly where the API runs inside the
  container. To change it later: **Settings** → **Variables and secrets**.
- A Public Space means anyone with the link can also download
  `models/final_pipeline.joblib`. That is normal for a demo. If you would rather
  not, keep the Space Private and log in during the defense.
