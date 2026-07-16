import * as THREE from "three";
import { SplatMesh, SparkRenderer, SparkControls } from "@sparkjsdev/spark";

const dropzone = document.getElementById("dropzone");
const dropInner = document.getElementById("dropInner");
const fileInput = document.getElementById("fileInput");
const plyInput = document.getElementById("plyInput");
const previewImage = document.getElementById("previewImage");
const runBtn = document.getElementById("runBtn");
const clearBtn = document.getElementById("clearBtn");
const lastBtn = document.getElementById("lastBtn");
const againBtn = document.getElementById("againBtn");
const resetViewBtn = document.getElementById("resetViewBtn");
const downloadBtn = document.getElementById("downloadBtn");
const statusText = document.getElementById("statusText");
const progress = document.getElementById("progress");
const uploadStage = document.getElementById("uploadStage");
const viewerStage = document.getElementById("viewerStage");
const viewerLoading = document.getElementById("viewerLoading");
const resultStats = document.getElementById("resultStats");
const deviceMeta = document.getElementById("deviceMeta");
const viewerRoot = document.getElementById("viewer");
const resetLookBtn = document.getElementById("resetLookBtn");
const envSwatches = document.getElementById("envSwatches");

const lookControls = {
  brightness: document.getElementById("lookBrightness"),
  contrast: document.getElementById("lookContrast"),
  saturation: document.getElementById("lookSaturation"),
  warmth: document.getElementById("lookWarmth"),
  tint: document.getElementById("lookTint"),
  opacity: document.getElementById("lookOpacity"),
  softness: document.getElementById("lookSoftness"),
  falloff: document.getElementById("lookFalloff"),
  sharpness: document.getElementById("lookSharpness"),
};

const LOOK_DEFAULTS = {
  brightness: 1,
  contrast: 1,
  saturation: 1,
  warmth: 0,
  tint: 0,
  opacity: 1,
  softness: 0.3,
  falloff: 1,
  sharpness: 1,
  background: "#06080b",
};

let selectedFile = null;
let objectUrl = null;
let studio = null;
let retainedBlobUrl = null;

async function initHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const bits = [data.backend === "coreml" ? "Core ML" : data.device];
    if (data.compute_units) {
      const labels = {
        "cpu-gpu": "CPU + Apple GPU",
        "cpu-ne": "CPU + Neural Engine",
        all: "All compute units",
      };
      bits.push(labels[data.compute_units] || data.compute_units);
    }
    if (data.model_ready === false) bits.push("model missing");
    deviceMeta.textContent = bits.join(" · ");
  } catch {
    deviceMeta.textContent = "offline";
  }
}

async function initLastResult() {
  try {
    const res = await fetch("/api/results");
    const data = await res.json();
    if (data.latest) {
      lastBtn.hidden = false;
      lastBtn.dataset.plyUrl = data.latest.ply_url;
      lastBtn.dataset.meta = JSON.stringify(data.latest);
    }
  } catch {
    // ignore
  }
}

function setStatus(message, isError = false) {
  statusText.textContent = message || "";
  statusText.classList.toggle("is-error", Boolean(isError));
}

function setBusy(busy) {
  runBtn.disabled = busy || !selectedFile;
  progress.hidden = !busy;
  dropzone.style.pointerEvents = busy ? "none" : "";
}

function setViewerLoading(visible, text = "Loading splat…") {
  viewerLoading.hidden = !visible;
  viewerLoading.textContent = text;
}

function resetSelection() {
  selectedFile = null;
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
  previewImage.hidden = true;
  previewImage.removeAttribute("src");
  dropzone.classList.remove("has-image");
  clearBtn.hidden = true;
  runBtn.disabled = true;
  fileInput.value = "";
  setStatus("");
}

function isImageFile(file) {
  if (!file) return false;
  // Safari often leaves file.type empty (or octet-stream) for Photos / Finder picks.
  const type = (file.type || "").toLowerCase();
  if (type.startsWith("image/")) return true;
  if (type === "application/octet-stream" || type === "") {
    return /\.(jpe?g|png|gif|webp|bmp|heic|heif|tif{1,2})$/i.test(file.name || "");
  }
  return false;
}

function acceptFile(file) {
  if (!isImageFile(file)) {
    setStatus("Please choose an image file.", true);
    return;
  }

  selectedFile = file;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  previewImage.src = objectUrl;
  previewImage.hidden = false;
  dropzone.classList.add("has-image");
  clearBtn.hidden = false;
  runBtn.disabled = false;
  setStatus(`Ready · ${file.name}`);
}

class SharpStudio {
  constructor(container) {
    this.container = container;
    this.depthFocus = 2.0;
    this.splatMesh = null;
    this.disposed = false;
    this.look = { ...LOOK_DEFAULTS };

    void container.offsetHeight;
    const width = Math.max(container.clientWidth, 2);
    const height = Math.max(container.clientHeight, 2);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(this.look.background);

    // SHARP PLY uses OpenCV coordinates: Y-down, Z-forward.
    this.camera = new THREE.PerspectiveCamera(45, width / height, 0.01, 500);
    this.camera.up.set(0, -1, 0);
    this.camera.position.set(0, 0, 0);

    this.renderer = new THREE.WebGLRenderer({
      antialias: false,
      alpha: false,
      powerPreference: "high-performance",
    });
    this.renderer.setClearColor(new THREE.Color(this.look.background), 1);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(width, height, false);
    container.appendChild(this.renderer.domElement);

    this.spark = new SparkRenderer({ renderer: this.renderer });
    this.spark.blurAmount = this.look.softness;
    this.spark.falloff = this.look.falloff;
    this.spark.focalAdjustment = this.look.sharpness;
    this.scene.add(this.spark);

    this.controls = new SparkControls({ canvas: this.renderer.domElement });
    if (this.controls.fpsMovement) {
      this.controls.fpsMovement.moveSpeed = 1.25;
    }

    this.onResize = () => this.resize();
    window.addEventListener("resize", this.onResize);
    this.onKeyDown = (event) => {
      if (event.key === "r" || event.key === "R") {
        if (event.target.closest("input, textarea, button, a")) return;
        event.preventDefault();
        this.resetView();
      }
    };
    window.addEventListener("keydown", this.onKeyDown);

    this.renderer.setAnimationLoop(() => {
      if (this.disposed) return;
      this.camera.up.set(0, -1, 0);
      this.controls.update(this.camera);
      this.renderer.render(this.scene, this.camera);
    });
  }

  setBackground(hex) {
    this.look.background = hex;
    const color = new THREE.Color(hex);
    this.scene.background = color;
    this.renderer.setClearColor(color, 1);
  }

  applyLook(partial = {}) {
    Object.assign(this.look, partial);

    const brightness = Number(this.look.brightness);
    const contrast = Number(this.look.contrast);
    const saturation = Number(this.look.saturation);
    const warmth = Number(this.look.warmth);
    const tint = Number(this.look.tint);

    // Start from mid-gray, push contrast around midtones, then recolor.
    let r = 0.5 + (1 - 0.5) * contrast;
    let g = 0.5 + (1 - 0.5) * contrast;
    let b = 0.5 + (1 - 0.5) * contrast;

    // Saturation around luminance of white base.
    const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    r = luma + (r - luma) * saturation;
    g = luma + (g - luma) * saturation;
    b = luma + (b - luma) * saturation;

    // Warmth: orange ↔ cyan. Tint: magenta ↔ green.
    r += warmth * 0.18 - tint * 0.08;
    g += -Math.abs(warmth) * 0.04 + tint * 0.14;
    b += -warmth * 0.2 - tint * 0.06;

    r = Math.min(Math.max(r * brightness, 0), 3);
    g = Math.min(Math.max(g * brightness, 0), 3);
    b = Math.min(Math.max(b * brightness, 0), 3);

    if (this.splatMesh) {
      this.splatMesh.recolor.setRGB(r, g, b);
      this.splatMesh.opacity = Number(this.look.opacity);
      this.splatMesh.updateGenerator?.();
    }

    this.spark.blurAmount = Number(this.look.softness);
    this.spark.falloff = Number(this.look.falloff);
    this.spark.focalAdjustment = Number(this.look.sharpness);
    this.spark.needsUpdate = true;
  }

  syncLookFromUi() {
    this.applyLook({
      brightness: lookControls.brightness.value,
      contrast: lookControls.contrast.value,
      saturation: lookControls.saturation.value,
      warmth: lookControls.warmth.value,
      tint: lookControls.tint.value,
      opacity: lookControls.opacity.value,
      softness: lookControls.softness.value,
      falloff: lookControls.falloff.value,
      sharpness: lookControls.sharpness.value,
    });
  }

  resetLook() {
    for (const [key, value] of Object.entries(LOOK_DEFAULTS)) {
      if (key === "background") continue;
      if (lookControls[key]) lookControls[key].value = String(value);
    }
    this.setBackground(LOOK_DEFAULTS.background);
    envSwatches.querySelectorAll(".swatch").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.bg === LOOK_DEFAULTS.background);
    });
    this.syncLookFromUi();
  }

  resize() {
    if (this.disposed) return;
    const width = Math.max(this.container.clientWidth, 2);
    const height = Math.max(this.container.clientHeight, 2);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  applyCameraIntrinsics({ width, height, focalPx }) {
    if (width > 0 && height > 0 && focalPx > 0) {
      const fovY = (2 * Math.atan(height / (2 * focalPx)) * 180) / Math.PI;
      this.camera.fov = Math.min(Math.max(fovY, 20), 100);
      this.camera.updateProjectionMatrix();
    }
  }

  resetView() {
    this.camera.position.set(0, 0, 0);
    this.camera.up.set(0, -1, 0);
    this.camera.lookAt(0, 0, this.depthFocus);
    this.camera.updateMatrixWorld(true);
  }

  async loadPly(url, meta = {}) {
    if (this.splatMesh) {
      this.scene.remove(this.splatMesh);
      this.splatMesh.dispose?.();
      this.splatMesh = null;
    }

    this.applyCameraIntrinsics(meta);
    this.depthFocus = Math.max(2.0, Number(meta.depthFocus) || 2.0);

    const splat = new SplatMesh({ url });
    this.scene.add(splat);
    await splat.initialized;
    this.splatMesh = splat;

    try {
      const box = splat.getBoundingBox(true);
      if (box) {
        const minZ = box.min.z;
        const maxZ = box.max.z;
        this.depthFocus = Math.max(2.0, minZ + 0.1 * (maxZ - minZ));
      }
    } catch (err) {
      console.warn("Bounding box unavailable, using default focus", err);
    }

    this.resetView();
    this.resize();
    this.syncLookFromUi();
    this.container.focus({ preventScroll: true });
  }

  dispose() {
    this.disposed = true;
    this.renderer.setAnimationLoop(null);
    window.removeEventListener("resize", this.onResize);
    window.removeEventListener("keydown", this.onKeyDown);
    if (this.splatMesh) {
      this.scene.remove(this.splatMesh);
      this.splatMesh.dispose?.();
      this.splatMesh = null;
    }
    this.scene.remove(this.spark);
    this.spark.dispose?.();
    this.renderer.dispose();
    this.renderer.forceContextLoss?.();
    this.renderer.domElement.remove();
  }

  pause() {
    if (this.disposed) return;
    this.renderer.setAnimationLoop(null);
  }

  resume() {
    if (this.disposed) return;
    this.renderer.setAnimationLoop(() => {
      if (this.disposed) return;
      this.camera.up.set(0, -1, 0);
      this.controls.update(this.camera);
      this.renderer.render(this.scene, this.camera);
    });
  }
}

function requestUnloadModel() {
  try {
    fetch("/api/unload", { method: "POST", keepalive: true }).catch(() => {});
  } catch {
    // ignore
  }
}

function destroyStudio() {
  if (!studio) return;
  studio.dispose();
  studio = null;
  viewerRoot.replaceChildren();
  if (retainedBlobUrl) {
    URL.revokeObjectURL(retainedBlobUrl);
    retainedBlobUrl = null;
  }
  requestUnloadModel();
}

async function openViewer(payload) {
  uploadStage.hidden = true;
  viewerStage.hidden = false;
  setViewerLoading(true, "Loading colored splat… (~may take a few seconds)");

  await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));

  destroyStudio();

  const stats = [];
  if (payload.num_gaussians) {
    stats.push(`<div>${Number(payload.num_gaussians).toLocaleString()} gaussians</div>`);
  }
  if (payload.width && payload.height) {
    const focal = payload.focal_px ? ` · f≈${Math.round(payload.focal_px)}px` : "";
    stats.push(`<div>${payload.width}×${payload.height}${focal}</div>`);
  }
  if (payload.device) stats.push(`<div>device ${payload.device}</div>`);
  if (payload.source) stats.push(`<div>${payload.source}</div>`);
  resultStats.innerHTML = stats.join("") || "<div>loading…</div>";

  if (payload.download_url) {
    downloadBtn.hidden = false;
    downloadBtn.href = payload.download_url;
  } else if (payload.ply_url && !String(payload.ply_url).startsWith("blob:")) {
    downloadBtn.hidden = false;
    downloadBtn.href = `${payload.ply_url}?download=1`;
  } else {
    downloadBtn.hidden = true;
  }

  studio = new SharpStudio(viewerRoot);
  try {
    await studio.loadPly(payload.ply_url, {
      width: payload.width,
      height: payload.height,
      focalPx: payload.focal_px,
    });
    resultStats.innerHTML = stats.join("") || "<div>splat loaded</div>";
    setViewerLoading(false);
  } catch (err) {
    setViewerLoading(false);
    console.error(err);
    throw err;
  }
}

async function runPrediction() {
  if (!selectedFile) return;

  setBusy(true);
  setStatus("Running SHARP with Core ML… first run may compile the model once.");

  const form = new FormData();
  form.append("file", selectedFile, selectedFile.name);

  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "Prediction failed.");
    setStatus("Scene ready — click the viewer, then fly with WASD.");
    await openViewer(data);
    initLastResult();
  } catch (err) {
    console.error(err);
    setStatus(err.message || "Something went wrong.", true);
  } finally {
    setBusy(false);
  }
}

async function openLocalPly(file) {
  if (!file?.name.toLowerCase().endsWith(".ply")) {
    setStatus("Please choose a .ply Gaussian splat file.", true);
    return;
  }

  setBusy(true);
  setStatus(`Loading ${file.name}…`);
  const url = URL.createObjectURL(file);
  retainedBlobUrl = url;

  try {
    await openViewer({
      ply_url: url,
      source: file.name,
      num_gaussians: null,
    });
    setStatus("Scene ready — click the viewer, then fly with WASD.");
  } catch (err) {
    console.error(err);
    setStatus(err.message || "Failed to load PLY.", true);
    destroyStudio();
    viewerStage.hidden = true;
    uploadStage.hidden = false;
  } finally {
    setBusy(false);
  }
}

function backToUpload() {
  destroyStudio();
  setViewerLoading(false);
  viewerStage.hidden = true;
  uploadStage.hidden = false;
  resetSelection();
  requestUnloadModel();
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    studio?.pause();
    requestUnloadModel();
  } else if (studio && !viewerStage.hidden) {
    studio.resume();
  }
});

window.addEventListener("pagehide", () => {
  destroyStudio();
  requestUnloadModel();
});

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("is-dragging");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("is-dragging");
});

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("is-dragging");
  const file = event.dataTransfer?.files?.[0];
  if (!file) return;
  if (file.name.toLowerCase().endsWith(".ply")) {
    openLocalPly(file);
    return;
  }
  acceptFile(file);
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) acceptFile(file);
});

plyInput.addEventListener("change", () => {
  const file = plyInput.files?.[0];
  if (file) openLocalPly(file);
  plyInput.value = "";
});

lastBtn.addEventListener("click", async () => {
  try {
    const meta = JSON.parse(lastBtn.dataset.meta || "{}");
    setStatus("Opening last result…");
    await openViewer(meta);
    setStatus("Scene ready — click the viewer, then fly with WASD.");
  } catch (err) {
    setStatus(err.message || "Failed to open last result.", true);
  }
});

runBtn.addEventListener("click", runPrediction);
clearBtn.addEventListener("click", (event) => {
  event.preventDefault();
  event.stopPropagation();
  resetSelection();
});
againBtn.addEventListener("click", backToUpload);
resetViewBtn.addEventListener("click", () => studio?.resetView());
resetLookBtn.addEventListener("click", () => studio?.resetLook());

for (const input of Object.values(lookControls)) {
  input.addEventListener("input", () => studio?.syncLookFromUi());
}

envSwatches.addEventListener("click", (event) => {
  const btn = event.target.closest(".swatch");
  if (!btn) return;
  envSwatches.querySelectorAll(".swatch").forEach((node) => node.classList.remove("is-active"));
  btn.classList.add("is-active");
  studio?.setBackground(btn.dataset.bg);
});

// Rely on the wrapping <label for="fileInput"> — extra .click() calls open the
// picker twice in Safari.

initHealth();
initLastResult();
