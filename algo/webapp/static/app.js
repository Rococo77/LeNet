// ---------- Canvas de dessin ----------
const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d");
const brushSize = document.getElementById("brush-size");
const clearBtn = document.getElementById("clear-btn");

function resetCanvas() {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

ctx.lineCap = "round";
ctx.lineJoin = "round";
ctx.strokeStyle = "#000000";
resetCanvas();

let drawing = false;
let lastPoint = null;

function getPoint(evt) {
  const rect = canvas.getBoundingClientRect();
  const x = (evt.clientX ?? evt.touches?.[0]?.clientX) - rect.left;
  const y = (evt.clientY ?? evt.touches?.[0]?.clientY) - rect.top;
  return { x: x * (canvas.width / rect.width), y: y * (canvas.height / rect.height) };
}

function startDraw(evt) {
  evt.preventDefault();
  drawing = true;
  lastPoint = getPoint(evt);
}

function moveDraw(evt) {
  if (!drawing) return;
  evt.preventDefault();
  const p = getPoint(evt);
  ctx.lineWidth = parseInt(brushSize.value, 10);
  ctx.beginPath();
  ctx.moveTo(lastPoint.x, lastPoint.y);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
  lastPoint = p;
}

function endDraw() {
  drawing = false;
  lastPoint = null;
}

canvas.addEventListener("mousedown", startDraw);
canvas.addEventListener("mousemove", moveDraw);
canvas.addEventListener("mouseup", endDraw);
canvas.addEventListener("mouseleave", endDraw);
canvas.addEventListener("touchstart", startDraw, { passive: false });
canvas.addEventListener("touchmove", moveDraw, { passive: false });
canvas.addEventListener("touchend", endDraw);

clearBtn.addEventListener("click", () => {
  resetCanvas();
  uploadPreview.hidden = true;
  uploadPreview.src = "";
  uploadInput.value = "";
  uploadedDataUrl = null;
});

// ---------- Upload ----------
const uploadInput = document.getElementById("upload-input");
const uploadPreview = document.getElementById("upload-preview");
let uploadedDataUrl = null;

uploadInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (ev) => {
    uploadedDataUrl = ev.target.result;
    uploadPreview.src = uploadedDataUrl;
    uploadPreview.hidden = false;
  };
  reader.readAsDataURL(file);
});

// ---------- Prédiction ----------
const predictBtn = document.getElementById("predict-btn");
const modelSelect = document.getElementById("model-select");
const invertCheck = document.getElementById("invert-check");
const resultEmpty = document.getElementById("result-empty");
const resultContent = document.getElementById("result-content");
const predictedDigit = document.getElementById("predicted-digit");
const confidenceValue = document.getElementById("confidence-value");
const resultModel = document.getElementById("result-model");
const probaList = document.getElementById("proba-list");
const probaTitle = document.getElementById("proba-title");

function getImageDataUrl() {
  if (uploadedDataUrl) {
    return { dataUrl: uploadedDataUrl, source: "upload" };
  }
  return { dataUrl: canvas.toDataURL("image/png"), source: "canvas" };
}

async function predict() {
  if (!modelSelect) return;
  const { dataUrl, source } = getImageDataUrl();
  predictBtn.disabled = true;
  predictBtn.textContent = "Calcul...";

  try {
    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: modelSelect.value,
        image: dataUrl,
        source: source,
        invert: invertCheck.checked,
        top_k: 10,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      alert("Erreur : " + (data.error || resp.statusText));
      return;
    }
    showResult(data);
  } catch (err) {
    alert("Erreur réseau : " + err.message);
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Prédire";
  }
}

function showResult(data) {
  resultEmpty.hidden = true;
  resultContent.hidden = false;

  predictedDigit.textContent = data.prediction;
  confidenceValue.textContent = `${(data.confidence * 100).toFixed(2)} %`;
  resultModel.textContent = `${data.model} (${data.activation} · ${data.classes_mode})`;

  // Décide quoi afficher : si peu de classes, toutes ; sinon le top-K
  const total = data.labels.length;
  const rows = total <= 12
    ? data.labels.map((char, i) => ({ char, index: i, prob: data.probabilities[i] }))
    : data.top;

  probaTitle.textContent = total <= 12
    ? `Probabilités (${total} classes)`
    : `Top ${rows.length} sur ${total} classes`;

  probaList.innerHTML = "";
  rows.forEach((row) => {
    const pct = (row.prob * 100).toFixed(2);
    const isTop = row.index === data.prediction_index;
    const el = document.createElement("div");
    el.className = "grid grid-cols-[1.5rem_1fr_3.5rem] items-center gap-3 text-sm";
    const barColor = isTop ? "bg-blue-600" : "bg-gray-300";
    const labelColor = isTop ? "text-blue-600 font-semibold" : "text-gray-700";
    el.innerHTML = `
      <span class="${labelColor} font-mono">${row.char}</span>
      <div class="h-2 bg-gray-100 rounded">
        <div class="h-2 ${barColor} rounded" style="width: ${pct}%"></div>
      </div>
      <span class="text-right text-xs tabular-nums ${labelColor}">${pct}%</span>
    `;
    probaList.appendChild(el);
  });
}

if (predictBtn) {
  predictBtn.addEventListener("click", predict);
}
