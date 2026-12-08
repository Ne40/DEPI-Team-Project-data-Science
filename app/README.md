# Road Risk Lab — UI refresh

Copy the contents of `app/` into the existing project's `app/` directory (back up existing files first). This patch does not contain or replace the model or any notebook. It automatically resolves `model/ui_bundle` relative to the project root. If needed, use Model connection in the sidebar to inspect missing files or override the path.

From Git Bash at the project root:

```bash
source .venv/Scripts/activate
python -m pip install streamlit altair
cd app
python -m streamlit run app.py
```

Use the same environment that trained the model. Only load trusted local model files. The interface shows experimental risk scores, not validated real-world probabilities. Saved reports are available offline when the model is missing. Syntax checked; no browser or full inference test was possible in this environment.
