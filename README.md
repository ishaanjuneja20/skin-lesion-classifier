# Lesion Reader — browser demo

A static web frontend that runs the trained skin lesion classifier **entirely
in the browser** — no backend server, so it works on GitHub Pages for free.

## How it works

The PyTorch model is exported once to **ONNX** format. The web page loads
that `.onnx` file with [onnxruntime-web](https://github.com/microsoft/onnxruntime)
and runs inference directly on the visitor's device when they upload an image.

## Setup

### 1. Export your trained model to ONNX

In the **same Colab session** where you trained the model (so `model` is
still in memory), run `export_to_onnx.py`. This downloads `model.onnx`
to your Colab environment — grab it from the file browser.

If you're starting a fresh Colab session, uncomment the three lines at the
top of the script that rebuild the architecture and reload `best_model.pth`
before exporting.

### 2. Add the model file to this folder

Place the exported file here:

```
webapp/
├── index.html
├── style.css
├── app.js
├── export_to_onnx.py
└── model/
    └── model.onnx   <-- put it here
```

### 3. Push to GitHub

```bash
git init
git add .
git commit -m "Add lesion classifier browser demo"
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

> **Note:** `model.onnx` for an EfficientNet-B0 is roughly 15–20 MB. GitHub
> handles this fine as a normal committed file (well under GitHub's 100 MB
> per-file limit), no Git LFS needed.

### 4. Turn on GitHub Pages

In your repo: **Settings → Pages → Build and deployment → Source: Deploy
from a branch → Branch: `main`, folder: `/ (root)` (or `/webapp` if you put
this folder inside a larger repo) → Save**.

GitHub gives you a live URL within a minute or two, typically:
`https://<your-username>.github.io/<your-repo>/`

### 5. Test it

Open the URL, upload a skin lesion photo, and you should see a prediction
appear within a second or two (first load is slower while the model
downloads to the browser — after that it's cached).

## Local testing (optional, before pushing)

Browsers block `fetch()` on local files opened directly, so serve the folder
over a tiny local server instead of double-clicking `index.html`:

```bash
cd webapp
python3 -m http.server 8000
```

Then open `http://localhost:8000`.

## Notes

- The class order in `app.js` (`CLASSES` array) must match the order your
  model was trained with — it's already set to match the training notebook's
  alphabetically-sorted `dx` codes, so leave it as is unless you change the
  training label encoding.
- This is a student project demo, not a diagnostic tool — the page says so,
  and that disclaimer should stay.
