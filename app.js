// Class order MUST match the sorted `dx` codes used when training
// (label_encoder = {c:i for i,c in enumerate(sorted(df['dx'].unique()))})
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

const loupe = document.getElementById("loupe");
const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");
const loupeEmpty = document.getElementById("loupeEmpty");
const scanLine = document.getElementById("scanLine");
const statusEl = document.getElementById("status");
const readout = document.getElementById("readout");
const topClassEl = document.getElementById("topClass");
const barsEl = document.getElementById("bars");
const resetBtn = document.getElementById("resetBtn");

let session = null;
let modelReady = false;

function setStatus(text) {
  statusEl.textContent = text;
}

async function loadModel() {
  try {
    setStatus("Loading model \u2026 (first load only, a few seconds)");
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
    });
    modelReady = true;
    setStatus("Ready. Drop an image or click the lens to upload.");
  } catch (err) {
    console.error(err);
    setStatus("Could not load model.onnx \u2014 check the console and the model/ folder.");
  }
}
loadModel();

// ---- Upload interactions ----
loupe.addEventListener("click", () => fileInput.click());
loupe.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});

["dragenter", "dragover"].forEach((evt) =>
  loupe.addEventListener(evt, (e) => { e.preventDefault(); loupe.classList.add("dragover"); })
);
["dragleave", "drop"].forEach((evt) =>
  loupe.addEventListener(evt, (e) => { e.preventDefault(); loupe.classList.remove("dragover"); })
);
loupe.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});
fileInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) handleFile(file);
});

resetBtn.addEventListener("click", () => {
  readout.hidden = true;
  preview.style.display = "none";
  loupeEmpty.style.display = "flex";
  fileInput.value = "";
  setStatus("Waiting for an image.");
});

function handleFile(file) {
  if (!modelReady) {
    setStatus("Model still loading, try again in a moment \u2026");
    return;
  }
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = async () => {
    preview.src = url;
    preview.style.display = "block";
    loupeEmpty.style.display = "none";
    readout.hidden = true;
    scanLine.classList.add("active");
    setStatus("Analyzing \u2026");
    try {
      const scores = await runInference(img);
      renderResults(scores);
      setStatus("Done. Not a diagnosis \u2014 educational demo only.");
    } catch (err) {
      console.error(err);
      setStatus("Something went wrong running the model \u2014 check the console.");
    }
    scanLine.classList.remove("active");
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

  topClassEl.textContent = ranked[0].label;
  barsEl.innerHTML = "";

  ranked.slice(0, 3).forEach(({ label, p }) => {
    const pct = (p * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-label"><span>${label}</span><span>${pct}%</span></div>
      <div class="bar-track"><div class="bar-fill"></div></div>
    `;
    barsEl.appendChild(row);
    requestAnimationFrame(() => {
      row.querySelector(".bar-fill").style.width = pct + "%";
    });
  });

  readout.hidden = false;
}
