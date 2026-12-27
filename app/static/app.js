"use strict";

const state = {
  models: [],
  samples: [],
  currentSource: null, // { type: 'sample', id, name } | { type: 'file', file, name }
  lastResult: null,
  lastBatch: null,
  viewMode: "overlay", // 'raw' | 'enhanced' | 'overlay'
  preprocessMode: "raw",
  rawImg: null,
  enhImg: null,
  zoom: 1,
  panX: 0,
  panY: 0,
  isDragging: false,
  dragStartX: 0,
  dragStartY: 0,
  hoverClassName: null,
  lockedClassName: null,
  detectSeq: 0,
};

const PREPROCESS_CN = {
  raw: "原图模式",
  clahe: "局部对比度增强",
  shadow_clean: "形态学去阴影增强",
};

const clsLabel = (item) => item?.class_name_cn || item?.class_name || "";
const modelDisplayName = (m) => m?.display_name || m?.label || "";
const modelTrackLabel = (m) => m?.track_label || m?.track || "";

function modelDatasetDesc(m) {
  if (!m) return "";
  const exp = (m.exp_name || "").toLowerCase();
  const disp = m.display_name || m.label || "";
  const track = m.track_label || m.track || "";
  const isTrackB = exp.includes("track_b") || exp.startsWith("exp07") || track.includes("9类");
  if (isTrackB) {
    if (exp.includes("digitize_only") || disp.includes("仅白纸")) {
      return "仅 Digitize-HCD 白纸对照(9类)";
    }
    return "Digitize-HCD + CGHD1152 白纸与实拍联合(9类)";
  }
  return "Digitize-HCD 白纸扫描(17类)";
}

function formatModelMetaText(m) {
  return `${modelDatasetDesc(m)} · 默认输入 ${m.default_imgsz}px · 体积 ${m.size_mb} MB`;
}

function formatBackendText(info) {
  if (!info) return "—";
  const b = (info.backend || "").toLowerCase();
  const dev = info.device || "";
  if (b === "onnx") return `ONNX (${dev})`;
  if (b === "pt") return `PyTorch (${dev})`;
  return `${(info.backend || "").toUpperCase()} (${dev})`;
}

const el = (id) => document.getElementById(id);

function showToast(msg, duration = 2600) {
  const t = el("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => { t.hidden = true; }, duration);
}

function activeHighlightName() {
  return state.hoverClassName !== null ? state.hoverClassName : state.lockedClassName;
}

function getLockedClassId() {
  if (state.lockedClassName === null || !state.lastResult) return null;
  const row = (state.lastResult.bom || []).find((r) => r.class_name === state.lockedClassName);
  return row ? row.class_id : null;
}

function buildSourceFormData(extra = {}) {
  const fd = new FormData();
  if (state.currentSource.type === "sample") {
    fd.append("sample_id", state.currentSource.id);
  } else {
    fd.append("file", state.currentSource.file);
  }
  fd.append("model_path", el("modelSelect").value || "");
  fd.append("conf", el("confSlider").value);
  fd.append("iou", el("iouSlider").value);
  fd.append("preprocess_mode", state.preprocessMode);
  Object.entries(extra).forEach(([k, v]) => {
    if (v !== null && v !== undefined) fd.append(k, String(v));
  });
  return fd;
}

function loadImageObj(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

function resizeCanvasAndFit(resetFit = false) {
  const stage = el("canvasStage");
  const canvas = el("resultCanvas");
  const dpr = window.devicePixelRatio || 1;
  const w = stage.clientWidth;
  const h = stage.clientHeight;
  if (w <= 0 || h <= 0) return;

  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);

  const img = state.viewMode === "raw" ? state.rawImg : (state.enhImg || state.rawImg);
  if (resetFit && img) {
    const pad = 28;
    const fit = Math.min((w - pad) / img.naturalWidth, (h - pad) / img.naturalHeight, 1.5);
    state.zoom = Math.max(0.1, fit);
    state.panX = (w - img.naturalWidth * state.zoom) * 0.5;
    state.panY = (h - img.naturalHeight * state.zoom) * 0.5;
  }
  drawCanvas();
}

function drawCanvas() {
  const canvas = el("resultCanvas");
  const stage = el("canvasStage");
  const dpr = window.devicePixelRatio || 1;
  const w = stage.clientWidth;
  const h = stage.clientHeight;
  const ctx = canvas.getContext("2d");

  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const img = state.viewMode === "raw" ? state.rawImg : (state.enhImg || state.rawImg);
  el("canvasOverlayMsg").hidden = Boolean(img);
  el("zoomReadout").textContent = `${Math.round(state.zoom * 100)}%`;

  if (!img) {
    ctx.restore();
    return;
  }

  ctx.translate(state.panX, state.panY);
  ctx.scale(state.zoom, state.zoom);

  // Subtle card shadow behind circuit image
  ctx.save();
  ctx.shadowColor = "rgba(15, 23, 42, 0.14)";
  ctx.shadowBlur = 18 / state.zoom;
  ctx.drawImage(img, 0, 0);
  ctx.restore();

  if (state.viewMode === "overlay" && state.lastResult) {
    const dets = state.lastResult.detections || [];
    const hlName = activeHighlightName();
    const invZ = 1 / Math.max(state.zoom, 0.15);
    const lineW = Math.max(1.5, 2.2 * invZ);
    const fontSize = Math.max(11, Math.min(18, 12.5 * invZ));
    ctx.font = `600 ${fontSize}px "Microsoft YaHei", "Segoe UI", sans-serif`;

    // Draw dimmed boxes first when highlighting a class
    if (hlName !== null) {
      dets.forEach((d) => {
        if (d.class_name === hlName) return;
        const [x1, y1, x2, y2] = d.bbox_xyxy;
        ctx.save();
        ctx.globalAlpha = 0.2;
        ctx.strokeStyle = d.color_hex || "#64748b";
        ctx.lineWidth = Math.max(1, lineW * 0.75);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.restore();
      });
    }

    // Draw active / highlighted boxes on top
    dets.forEach((d) => {
      if (hlName !== null && d.class_name !== hlName) return;
      const [x1, y1, x2, y2] = d.bbox_xyxy;
      const bw = x2 - x1;
      const bh = y2 - y1;
      const color = d.color_hex || "#2563eb";
      const isHl = hlName !== null && d.class_name === hlName;

      ctx.save();
      if (isHl) {
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.14;
        ctx.fillRect(x1, y1, bw, bh);
        ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = isHl ? lineW * 1.6 : lineW;
      ctx.strokeRect(x1, y1, bw, bh);

      const label = `${clsLabel(d)} ${(d.confidence * 100).toFixed(0)}%`;
      const padX = 5 * invZ;
      const boxH = fontSize + 6 * invZ;
      const textW = ctx.measureText(label).width;
      const tagY = Math.max(0, y1 - boxH);

      ctx.fillStyle = color;
      ctx.fillRect(x1, tagY, textW + padX * 2, boxH);
      ctx.fillStyle = "#ffffff";
      ctx.textBaseline = "middle";
      ctx.fillText(label, x1 + padX, tagY + boxH * 0.52);
      ctx.restore();
    });
  }

  ctx.restore();
  updateHighlightChip();
}

function updateHighlightChip() {
  const chip = el("highlightClearBtn");
  const hlName = activeHighlightName();
  if (hlName === null || !state.lastResult) {
    chip.hidden = true;
    return;
  }
  const row = (state.lastResult.bom || []).find((r) => r.class_name === hlName);
  if (!row) {
    chip.hidden = true;
    return;
  }
  const suffix = state.lockedClassName !== null ? "（已锁定 · 点击解除）" : "";
  chip.textContent = `高亮：${clsLabel(row)} × ${row.count}${suffix}`;
  chip.hidden = false;
}

function renderResultsUI(data) {
  el("metricInferMs").textContent = `${data.timing.inference_ms.toFixed(1)} ms`;
  el("metricPreMs").textContent = `预处理 ${data.timing.preprocess_ms.toFixed(1)} ms`;
  el("metricFps").textContent = `${data.timing.fps.toFixed(1)}`;
  el("metricTotal").textContent = `${data.total_count}`;
  el("metricClasses").textContent = `${data.bom.length} 类元器件`;
  el("metricBackend").textContent = formatBackendText(data.model_info);
  el("metricBackend").title = modelDisplayName(data.model_info);
  el("metricImgsz").textContent = `${modelTrackLabel(data.model_info)} · ${data.model_info.imgsz}px`;
  el("metricImgsz").title = modelDisplayName(data.model_info);
  el("coordInfo").textContent = `尺寸：${data.image_size.width} × ${data.image_size.height} px`;
  el("currentImageLabel").textContent = data.source_name || state.currentSource?.name || "图像";

  el("exportPngBtn").disabled = false;
  el("exportCsvBtn").disabled = false;
  el("exportJsonBtn").disabled = false;

  // Render interactive BOM table
  const tbody = el("bomTableBody");
  tbody.innerHTML = "";
  if (!data.bom || data.bom.length === 0) {
    tbody.innerHTML = `<tr><td colspan="3" class="empty-cell">当前阈值下未检出元器件</td></tr>`;
    return;
  }

  // Clear locked highlight if class no longer present
  if (state.lockedClassName !== null && !data.bom.some((r) => r.class_name === state.lockedClassName)) {
    state.lockedClassName = null;
  }

  data.bom.forEach((row) => {
    const tr = document.createElement("tr");
    tr.className = "bom-row" + (state.lockedClassName === row.class_name ? " active" : "");
    tr.dataset.className = row.class_name;
    tr.title = `${clsLabel(row)}（${row.class_name}）`;
    tr.innerHTML = `
      <td><div class="bom-cls"><span class="color-dot" style="background:${row.color_hex}"></span><span>${clsLabel(row)}</span></div></td>
      <td class="num"><span class="count-badge">${row.count}</span></td>
      <td class="num">${(row.avg_confidence * 100).toFixed(1)}%</td>
    `;
    tr.addEventListener("mouseenter", () => {
      state.hoverClassName = row.class_name;
      drawCanvas();
    });
    tr.addEventListener("mouseleave", () => {
      state.hoverClassName = null;
      drawCanvas();
    });
    tr.addEventListener("click", () => {
      state.lockedClassName = state.lockedClassName === row.class_name ? null : row.class_name;
      document.querySelectorAll(".bom-row").forEach((elRow) => elRow.classList.remove("active"));
      if (state.lockedClassName !== null) tr.classList.add("active");
      drawCanvas();
    });
    tbody.appendChild(tr);
  });
}

async function runDetection(fitOnComplete = false) {
  if (!state.currentSource) return;
  const seq = ++state.detectSeq;
  el("loadingBanner").hidden = false;

  try {
    const resp = await fetch("/api/detect", {
      method: "POST",
      body: buildSourceFormData(),
    });
    const data = await resp.json();
    if (seq !== state.detectSeq) return; // Discard stale response
    if (!resp.ok) {
      throw new Error(data.detail || `HTTP ${resp.status}`);
    }

    const [rawImg, enhImg] = await Promise.all([
      loadImageObj(data.raw_image_b64),
      loadImageObj(data.enhanced_image_b64),
    ]);
    if (seq !== state.detectSeq) return;

    state.rawImg = rawImg;
    state.enhImg = enhImg;
    state.lastResult = data;
    renderResultsUI(data);
    resizeCanvasAndFit(fitOnComplete);
  } catch (err) {
    showToast(`检测失败：${err.message}`, 3600);
  } finally {
    if (seq === state.detectSeq) {
      el("loadingBanner").hidden = true;
    }
  }
}

async function exportArtifact(fmt) {
  if (!state.currentSource) return;
  try {
    showToast(`正在生成 ${fmt.toUpperCase()} 文件…`, 1800);
    const resp = await fetch("/api/export", {
      method: "POST",
      body: buildSourceFormData({
        export_format: fmt,
        highlight_class_id: getLockedClassId(),
      }),
    });
    if (!resp.ok) {
      const errData = await resp.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${resp.status}`);
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const stem = (state.currentSource.name || "circuit").replace(/\.[^.]+$/, "");
    a.href = url;
    a.download = fmt === "png" ? `${stem}_detected.png` : fmt === "csv" ? `${stem}_bom.csv` : `${stem}_result.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  } catch (err) {
    showToast(`导出失败：${err.message}`, 3200);
  }
}

async function runBatchDetection(fileList) {
  if (!fileList || fileList.length === 0) return;
  const fd = new FormData();
  Array.from(fileList).forEach((f) => fd.append("files", f));
  fd.append("model_path", el("modelSelect").value || "");
  fd.append("conf", el("confSlider").value);
  fd.append("iou", el("iouSlider").value);
  fd.append("preprocess_mode", state.preprocessMode);

  el("loadingBanner").hidden = false;
  try {
    const resp = await fetch("/api/detect_batch", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    state.lastBatch = data;
    renderBatchModal(data);
    el("openBatchModalBtn").hidden = false;
    el("batchModal").hidden = false;
  } catch (err) {
    showToast(`批量检测失败：${err.message}`, 3600);
  } finally {
    el("loadingBanner").hidden = true;
  }
}

function renderBatchModal(data) {
  const preText = PREPROCESS_CN[data.preprocess_mode] || data.preprocess_mode;
  el("batchModalSubtitle").textContent =
    `${modelDisplayName(data.model_info)} · 预处理：${preText}`;
  el("batchTotalImgs").textContent = data.total_images;
  el("batchTotalCount").textContent = data.total_components;
  el("batchTotalMs").textContent = `${data.total_inference_ms.toFixed(1)} ms`;

  const aggBody = el("batchAggBomBody");
  aggBody.innerHTML = data.aggregate_bom
    .map(
      (r) => `
      <tr>
        <td title="${r.class_name}"><div class="bom-cls"><span class="color-dot" style="background:${r.color_hex}"></span><span>${clsLabel(r)}</span></div></td>
        <td class="num"><strong>${r.count}</strong></td>
        <td class="num">${(r.avg_confidence * 100).toFixed(1)}%</td>
      </tr>`
    )
    .join("");

  const itemsBody = el("batchItemsBody");
  itemsBody.innerHTML = data.items
    .map((it) => {
      const top = (it.bom || []).slice(0, 3).map((b) => `${clsLabel(b)}×${b.count}`).join("、") || "无";
      return `
        <tr>
          <td>${it.source_name}</td>
          <td class="num">${it.total_count}</td>
          <td class="num">${it.timing.inference_ms.toFixed(1)}</td>
          <td>${top}</td>
        </tr>`;
    })
    .join("");
}

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function selectSample(sample) {
  state.currentSource = { type: "sample", id: sample.id, name: sample.filename };
  state.lockedClassName = null;
  document.querySelectorAll(".sample-tile").forEach((t) => {
    t.classList.toggle("active", t.dataset.sampleId === sample.id);
  });
  runDetection(true);
}

function handleSingleFile(file) {
  if (!file) return;
  state.currentSource = { type: "file", file, name: file.name };
  state.lockedClassName = null;
  document.querySelectorAll(".sample-tile").forEach((t) => t.classList.remove("active"));
  runDetection(true);
}

function bindEvents() {
  // Model select
  el("modelSelect").addEventListener("change", () => {
    const m = state.models.find((x) => x.rel_path === el("modelSelect").value);
    if (m) {
      el("modelMeta").textContent = formatModelMetaText(m);
    }
    runDetection(false);
  });

  // Sliders
  el("confSlider").addEventListener("input", () => {
    el("confValue").textContent = Number(el("confSlider").value).toFixed(2);
  });
  el("confSlider").addEventListener("change", () => runDetection(false));

  el("iouSlider").addEventListener("input", () => {
    el("iouValue").textContent = Number(el("iouSlider").value).toFixed(2);
  });
  el("iouSlider").addEventListener("change", () => runDetection(false));

  // Preprocessing radios
  document.querySelectorAll('input[name="preprocess"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      state.preprocessMode = radio.value;
      document.querySelectorAll(".radio-card").forEach((c) => c.classList.remove("active"));
      radio.closest(".radio-card").classList.add("active");
      runDetection(false);
    });
  });

  // View mode segmented buttons
  document.querySelectorAll("#viewModeSwitch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.mode;
      document.querySelectorAll("#viewModeSwitch .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      drawCanvas();
    });
  });

  // Single upload & dropzone
  const dz = el("dropZone");
  dz.addEventListener("click", () => el("singleFileInput").click());
  el("singleFileInput").addEventListener("change", (e) => {
    handleSingleFile(e.target.files[0]);
    e.target.value = "";
  });
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files?.length) handleSingleFile(e.dataTransfer.files[0]);
  });

  // Batch upload
  el("batchUploadBtn").addEventListener("click", () => el("batchFileInput").click());
  el("batchFileInput").addEventListener("change", (e) => {
    runBatchDetection(e.target.files);
    e.target.value = "";
  });

  // Highlight clear chip
  el("highlightClearBtn").addEventListener("click", () => {
    state.lockedClassName = null;
    state.hoverClassName = null;
    document.querySelectorAll(".bom-row").forEach((r) => r.classList.remove("active"));
    drawCanvas();
  });

  // Canvas zoom & pan
  const stage = el("canvasStage");
  const zoomAround = (factor, cx, cy) => {
    const newZoom = Math.min(8, Math.max(0.1, state.zoom * factor));
    const ratio = newZoom / state.zoom;
    state.panX = cx - (cx - state.panX) * ratio;
    state.panY = cy - (cy - state.panY) * ratio;
    state.zoom = newZoom;
    drawCanvas();
  };

  stage.addEventListener("wheel", (e) => {
    if (!state.rawImg) return;
    e.preventDefault();
    const rect = stage.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    zoomAround(e.deltaY < 0 ? 1.15 : 1 / 1.15, cx, cy);
  }, { passive: false });

  stage.addEventListener("mousedown", (e) => {
    if (e.button !== 0 || !state.rawImg) return;
    state.isDragging = true;
    state.dragStartX = e.clientX - state.panX;
    state.dragStartY = e.clientY - state.panY;
  });

  window.addEventListener("mousemove", (e) => {
    if (!state.isDragging) return;
    state.panX = e.clientX - state.dragStartX;
    state.panY = e.clientY - state.dragStartY;
    drawCanvas();
  });

  window.addEventListener("mouseup", () => { state.isDragging = false; });

  el("zoomInBtn").addEventListener("click", () => zoomAround(1.25, stage.clientWidth / 2, stage.clientHeight / 2));
  el("zoomOutBtn").addEventListener("click", () => zoomAround(0.8, stage.clientWidth / 2, stage.clientHeight / 2));
  el("zoomResetBtn").addEventListener("click", () => resizeCanvasAndFit(true));

  window.addEventListener("resize", () => resizeCanvasAndFit(false));

  // Exports
  el("exportPngBtn").addEventListener("click", () => exportArtifact("png"));
  el("exportCsvBtn").addEventListener("click", () => exportArtifact("csv"));
  el("exportJsonBtn").addEventListener("click", () => exportArtifact("json"));

  // Batch modal controls
  el("openBatchModalBtn").addEventListener("click", () => { el("batchModal").hidden = false; });
  el("closeBatchModalBtn").addEventListener("click", () => { el("batchModal").hidden = true; });
  el("batchExportJsonBtn").addEventListener("click", () => {
    if (!state.lastBatch) return;
    downloadBlob(JSON.stringify(state.lastBatch, null, 2), "batch_detection_report.json", "application/json;charset=utf-8");
  });
  el("batchExportCsvBtn").addEventListener("click", () => {
    if (!state.lastBatch) return;
    const lines = ["class_id,class_name_cn,class_name,total_count,avg_confidence"];
    state.lastBatch.aggregate_bom.forEach((r) => {
      lines.push(`${r.class_id},"${clsLabel(r)}","${r.class_name}",${r.count},${r.avg_confidence.toFixed(4)}`);
    });
    lines.push(`,"合计","TOTAL",${state.lastBatch.total_components},`);
    downloadBlob("\ufeff" + lines.join("\n"), "batch_bom_summary.csv", "text/csv;charset=utf-8");
  });
}

async function init() {
  bindEvents();
  try {
    const [health, modelsResp, samplesResp] = await Promise.all([
      fetch("/api/health").then((r) => r.json()),
      fetch("/api/models").then((r) => r.json()),
      fetch("/api/samples").then((r) => r.json()),
    ]);

    const pill = el("hwStatusPill");
    if (health.cuda_available) {
      pill.textContent = `GPU 就绪 · ${health.gpu_name}`;
      pill.className = "status-pill ok";
    } else {
      pill.textContent = "CPU 模式运行";
      pill.className = "status-pill warn";
    }

    state.models = modelsResp.models || [];
    const sel = el("modelSelect");
    sel.innerHTML = state.models
      .map((m) => `<option value="${m.rel_path}">${modelDisplayName(m)}</option>`)
      .join("");
    if (modelsResp.default_model_path) sel.value = modelsResp.default_model_path;
    const curM = state.models.find((x) => x.rel_path === sel.value);
    if (curM) {
      el("modelMeta").textContent = formatModelMetaText(curM);
    }

    state.samples = samplesResp.samples || [];
    const grid = el("sampleGrid");
    grid.innerHTML = state.samples
      .map(
        (s) => `
        <button class="sample-tile" data-sample-id="${s.id}" title="${s.title} (${s.filename})">
          <img src="${s.image_url}" alt="${s.title}" loading="lazy" />
          <div class="sample-meta">
            <div class="sample-title">${s.title}</div>
            <div class="sample-sub">${s.subtitle}</div>
          </div>
        </button>`
      )
      .join("");
    grid.querySelectorAll(".sample-tile").forEach((btn) => {
      const s = state.samples.find((x) => x.id === btn.dataset.sampleId);
      btn.addEventListener("click", () => selectSample(s));
    });

    // Auto-load first built-in sample for immediate live demonstration
    if (state.samples.length > 0) {
      selectSample(state.samples[0]);
    }
  } catch (err) {
    showToast(`初始化失败：${err.message}`, 4000);
  }
}

window.addEventListener("DOMContentLoaded", init);
