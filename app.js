const CLASSES = [
  "Actinic keratoses",
  "Basal cell carcinoma",
  "Benign keratosis-like lesions",
  "Dermatofibroma",
  "Melanoma",
  "Melanocytic nevi",
  "Vascular lesions",
];

const MEAN = [0.485, 0.456, 0.406];
const STD  = [0.229, 0.224, 0.225];
const IMG_SIZE = 224;
const MODEL_URL = "model/model.onnx";

const uploadBox = document.getElementById("uploadBox");
const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");
const uploadPlaceholder = document.getElementById("uploadPlaceholder");
const scanEl = document.getElementById("scan");
const badgeDot = document.getElementById("badgeDot");
const badgeText = document.getElementById("badgeText");
const filenameEl = document.getElementById("filenameEl");
const resultsEl = document.getElementById("results");
const resultListEl = document.getElementById("resultList");
const resetBtn = document.getElementById("resetBtn");

let session = null;
let modelReady = false;

function setBadge(text, state) {
  // state: 'busy' | 'ready' | 'error'
  badgeText.textContent = text;
  badgeDot.className = "dot" + (state ? " " + state : "");
}

async function loadModel() {
  try {
    setBadge("Loading model\u2026", "busy");
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
    });
    modelReady = true;
    setBadge("Ready", "ready");
  } catch (err) {
    console.error(err);
    setBadge("Model failed to load", "error");
  }
}
loadModel();

// ---- Upload interactions ----
uploadBox.addEventListener("click", () => fileInput.click());
uploadBox.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});

["dragenter", "dragover"].forEach((evt) =>
  uploadBox.addEventListener(evt, (e) => { e.preventDefault(); uploadBox.classList.add("dragover"); })
);
["dragleave", "drop"].forEach((evt) =>
  uploadBox.addEventListener(evt, (e) => { e.preventDefault(); uploadBox.classList.remove("dragover"); })
);
uploadBox.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});
fileInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) handleFile(file);
});

resetBtn.addEventListener("click", () => {
  resultsEl.hidden = true;
  preview.style.display = "none";
  uploadPlaceholder.style.display = "flex";
  fileInput.value = "";
  filenameEl.textContent = "";
  setBadge("Ready", "ready");
});

function handleFile(file) {
  if (!modelReady) {
    setBadge("Model still loading\u2026", "busy");
    return;
  }
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = async () => {
    preview.src = url;
    preview.style.display = "block";
    uploadPlaceholder.style.display = "none";
    filenameEl.textContent = file.name;
    resultsEl.hidden = true;
    scanEl.classList.add("active");
    setBadge("Analyzing\u2026", "busy");
    try {
      const scores = await runInference(img);
      renderResults(scores);
      setBadge("Ready", "ready");
    } catch (err) {
      console.error(err);
      setBadge("Error \u2014 check console", "error");
    }
    scanEl.classList.remove("active");
  };
  img.src = url;
}

// ---- Preprocessing + inference ----
async function runInference(imgEl) {
  const canvas = document.createElement("canvas");
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imgEl, 0, 0, IMG_SIZE, IMG_SIZE);
  const { data } = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);

  // HWC uint8 RGBA -> CHW float32, normalized like torchvision's ToTensor + Normalize
  const chw = new Float32Array(3 * IMG_SIZE * IMG_SIZE);
  const plane = IMG_SIZE * IMG_SIZE;
  for (let i = 0; i < plane; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    chw[i] = (r - MEAN[0]) / STD[0];
    chw[plane + i] = (g - MEAN[1]) / STD[1];
    chw[2 * plane + i] = (b - MEAN[2]) / STD[2];
  }

  const tensor = new ort.Tensor("float32", chw, [1, 3, IMG_SIZE, IMG_SIZE]);
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const results = await session.run({ [inputName]: tensor });
  const logits = results[outputName].data;
  return softmax(Array.from(logits));
}

function softmax(arr) {
  const max = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

function renderResults(scores) {
  const ranked = scores
    .map((p, i) => ({ label: CLASSES[i], p }))
    .sort((a, b) => b.p - a.p);

  resultListEl.innerHTML = "";

  ranked.slice(0, 3).forEach(({ label, p }, idx) => {
    const pct = (p * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = "result-row" + (idx === 0 ? " top" : "");
    row.innerHTML = `
      <span>${label}</span>
      <span class="result-bar"><span class="result-bar-fill"></span></span>
      <span class="result-pct">${pct}%</span>
    `;
    resultListEl.appendChild(row);
    requestAnimationFrame(() => {
      row.querySelector(".result-bar-fill").style.width = pct + "%";
    });
  });

  resultsEl.hidden = false;
}
