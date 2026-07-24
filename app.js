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
const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 52; // r=52 in the SVG

const uploadBox = document.getElementById("uploadBox");
const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");
const uploadPlaceholder = document.getElementById("uploadPlaceholder");
const scanEl = document.getElementById("scan");
const filenameEl = document.getElementById("filenameEl");
const badgeDot = document.getElementById("badgeDot");
const badgeText = document.getElementById("badgeText");

const readoutEmpty = document.getElementById("readoutEmpty");
const readoutBody = document.getElementById("readoutBody");
const gaugeFill = document.getElementById("gaugeFill");
const gaugePct = document.getElementById("gaugePct");
const topLabel = document.getElementById("topLabel");
const rowsEl = document.getElementById("rows");
const resetBtn = document.getElementById("resetBtn");

let session = null;
let modelReady = false;

function setBadge(text, state) {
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
  readoutBody.hidden = true;
  readoutEmpty.style.display = "flex";
  preview.style.display = "none";
  uploadPlaceholder.style.display = "flex";
  filenameEl.classList.remove("show");
  fileInput.value = "";
  setBadge("Ready", "ready");
  gaugeFill.style.strokeDashoffset = GAUGE_CIRCUMFERENCE;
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
    filenameEl.classList.add("show");
    readoutBody.hidden = true;
    readoutEmpty.style.display = "flex";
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

  const top = ranked[0];
  const topPct = (top.p * 100).toFixed(1);

  topLabel.textContent = top.label;
  gaugePct.textContent = topPct + "%";

  // Animate the gauge ring
  const offset = GAUGE_CIRCUMFERENCE * (1 - top.p);
  gaugeFill.style.strokeDashoffset = GAUGE_CIRCUMFERENCE; // reset
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      gaugeFill.style.strokeDashoffset = offset;
    });
  });

  rowsEl.innerHTML = "";
  ranked.slice(0, 3).forEach(({ label, p }) => {
    const pct = (p * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `
      <span class="row-label">${label}</span>
      <span class="row-pct">${pct}%</span>
      <span class="row-track"><span class="row-fill"></span></span>
    `;
    rowsEl.appendChild(row);
    requestAnimationFrame(() => {
      row.querySelector(".row-fill").style.width = pct + "%";
    });
  });

  readoutEmpty.style.display = "none";
  readoutBody.hidden = false;
}
