const state = {
  uploadedFile: null,
  activeTag: "roman_urdu",
  activeModel: "best",
  extraFeatures: [],
  batchResults: [],
  chartInstance: null,
};

document.addEventListener("DOMContentLoaded", () => {
  if (window.lucide) window.lucide.createIcons();
  bindNavigation();
  bindStep1();
  bindStep2();
  bindStep3();
  setActiveStep(1);
  loadSavedReports("roman_urdu", true);
});

function setActiveStep(stepNum) {
  [1, 2, 3].forEach((s) => {
    const sec = document.getElementById(`step-${s}-section`);
    if (sec) sec.classList.toggle("hidden", s !== stepNum);
  });
  document.querySelectorAll(".step-pill").forEach((pill) => {
    const s = Number(pill.dataset.step);
    pill.classList.toggle("active", s === stepNum);
    pill.classList.toggle("done", s < stepNum);
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function bindNavigation() {
  document.querySelectorAll(".step-pill").forEach((pill) => {
    pill.addEventListener("click", () => setActiveStep(Number(pill.dataset.step)));
  });
  document.getElementById("goto-step-2-btn").addEventListener("click", () => setActiveStep(2));
  document.getElementById("goto-step-3-btn").addEventListener("click", () => setActiveStep(3));
  document.getElementById("back-to-step-1-btn").addEventListener("click", () => setActiveStep(1));
  document.getElementById("back-to-step-2-btn").addEventListener("click", () => setActiveStep(2));
}

function bindStep1() {
  const dropzone = document.getElementById("csv-dropzone");
  const fileInput = document.getElementById("csv-file-input");
  const browseBtn = document.getElementById("browse-csv-btn");
  const presetBtn = document.getElementById("use-preset-btn");

  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) handleExternalCsvUpload(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) handleExternalCsvUpload(fileInput.files[0]);
  });

  presetBtn.addEventListener("click", async () => {
    const preset = document.getElementById("workspace-preset").value;
    state.uploadedFile = null;
    state.activeTag = preset;
    state.activeModel = "best";
    state.extraFeatures = [];
    syncTagSelectors();

    const res = await fetch(`/api/workspace-preview?dataset=${encodeURIComponent(preset)}`);
    if (!res.ok) return;
    const data = await res.json();
    renderDatasetPreview(data);
    loadSavedReports(preset, true);
  });
}

async function handleExternalCsvUpload(file) {
  state.uploadedFile = file;
  state.activeTag = "external";
  state.activeModel = "best";

  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch("/api/upload-preview", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) {
    alert(data.detail || "Could not parse CSV file.");
    return;
  }
  state.extraFeatures = data.feature_cols || [];
  renderDatasetPreview(data);
  renderDynamicExtraFields(state.extraFeatures);
  syncTagSelectors();
}

function renderDatasetPreview(data) {
  const box = document.getElementById("dataset-preview-box");
  box.classList.remove("hidden");

  document.getElementById("prev-name").textContent = data.name || "Dataset";
  document.getElementById("prev-shape").textContent = `${data.rows} x ${data.cols}`;
  document.getElementById("prev-cols").textContent = `${data.text_col || "None"} / ${data.label_col}`;
  document.getElementById("prev-feats").textContent = String((data.feature_cols || []).length);

  const thead = document.querySelector("#preview-table thead");
  const tbody = document.querySelector("#preview-table tbody");
  thead.innerHTML = "";
  tbody.innerHTML = "";

  const cols = data.columns || [];
  const headTr = document.createElement("tr");
  cols.slice(0, 6).forEach((c) => {
    const th = document.createElement("th");
    th.textContent = c;
    headTr.appendChild(th);
  });
  thead.appendChild(headTr);

  (data.preview || []).forEach((row) => {
    const tr = document.createElement("tr");
    cols.slice(0, 6).forEach((c) => {
      const td = document.createElement("td");
      const val = String(row[c] ?? "");
      td.textContent = val.length > 90 ? val.slice(0, 90) + "..." : val;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
}

function bindStep2() {
  document.getElementById("load-saved-report-btn").addEventListener("click", () => {
    loadSavedReports(state.activeTag, false);
  });

  document.getElementById("run-train-btn").addEventListener("click", async () => {
    const banner = document.getElementById("train-status-banner");
    const statusText = document.getElementById("train-status-text");
    const btn = document.getElementById("run-train-btn");

    banner.classList.remove("hidden");
    btn.disabled = true;

    try {
      if (state.uploadedFile) {
        statusText.textContent = "Training & testing all classic ML models on uploaded CSV (anti-overfitting enabled)...";
        const formData = new FormData();
        formData.append("file", state.uploadedFile);
        formData.append("tag", "external");
        const res = await fetch("/api/train-external", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Training failed");
        state.activeTag = "external";
        state.activeModel = "best";
        syncTagSelectors();
        renderComparisonResults(data.results || []);
        statusText.textContent = `Completed! Best non-overfitting model saved for "${state.uploadedFile.name}".`;
      } else {
        statusText.textContent = `Loading or running workspace models for "${state.activeTag}"...`;
        await loadSavedReports(state.activeTag, false);
        statusText.textContent = `Loaded evaluation results for "${state.activeTag}".`;
      }
    } catch (err) {
      statusText.textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });
}

async function loadSavedReports(tag, silent) {
  const res = await fetch(`/api/reports?dataset=${encodeURIComponent(tag)}`);
  if (!res.ok) {
    if (!silent) alert("No saved report found for this dataset yet. Train models first.");
    return;
  }
  const data = await res.json();
  if (data.results && data.results.length > 0) {
    renderComparisonResults(data.results);
  }
}

function renderComparisonResults(rows) {
  if (!rows || rows.length === 0) return;
  document.getElementById("train-results-box").classList.remove("hidden");

  const sorted = [...rows].sort((a, b) => {
    const aOk = a.overfit_status === "OK" ? 1 : 0;
    const bOk = b.overfit_status === "OK" ? 1 : 0;
    if (aOk !== bOk) return bOk - aOk;
    return Number(b.test_f1) - Number(a.test_f1);
  });

  const best = sorted[0];
  document.getElementById("kpi-best-model").textContent = best.model;
  document.getElementById("kpi-best-f1").textContent = Number(best.test_f1).toFixed(4);
  document.getElementById("kpi-best-acc").textContent = `${(Number(best.test_acc) * 100).toFixed(1)}%`;

  const overfitEl = document.getElementById("kpi-overfit");
  overfitEl.innerHTML =
    best.overfit_status === "OK"
      ? `<span class="badge badge-ok">SAFE (Gap ${best.overfit_gap})</span>`
      : `<span class="badge badge-warn">RISK (Gap ${best.overfit_gap})</span>`;

  const tbody = document.querySelector("#models-table tbody");
  tbody.innerHTML = "";
  sorted.forEach((r) => {
    const tr = document.createElement("tr");
    tr.style.cursor = "pointer";
    if (r.model === state.activeModel) tr.classList.add("selected-row");
    const badge =
      r.overfit_status === "OK"
        ? `<span class="badge badge-ok">OK</span>`
        : `<span class="badge badge-warn">OVERFIT_RISK</span>`;
    tr.innerHTML = `
      <td><strong>${r.model}</strong></td>
      <td class="mono">${Number(r.train_f1).toFixed(4)}</td>
      <td class="mono">${r.cv_f1 !== null && r.cv_f1 !== "" ? Number(r.cv_f1).toFixed(4) : "—"}</td>
      <td class="mono"><strong>${Number(r.test_f1).toFixed(4)}</strong></td>
      <td class="mono">${(Number(r.test_acc) * 100).toFixed(1)}%</td>
      <td class="mono">${Number(r.overfit_gap).toFixed(4)}</td>
      <td>${badge}</td>
    `;
    tr.addEventListener("click", () => {
      state.activeModel = r.model;
      document.querySelectorAll("#models-table tbody tr").forEach((row) => row.classList.remove("selected-row"));
      tr.classList.add("selected-row");
      updateActiveModelBadge();
    });
    tbody.appendChild(tr);
  });

  renderComparisonChart(sorted.slice(0, 12));
  updateActiveModelBadge();
}

function renderComparisonChart(rows) {
  const ctx = document.getElementById("comparison-chart");
  if (state.chartInstance) state.chartInstance.destroy();

  state.chartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: rows.map((r) => r.model),
      datasets: [
        { label: "Train F1", data: rows.map((r) => r.train_f1), backgroundColor: "#93C5FD" },
        { label: "CV F1", data: rows.map((r) => r.cv_f1 || 0), backgroundColor: "#3B82F6" },
        { label: "Test F1", data: rows.map((r) => r.test_f1), backgroundColor: "#1E40AF" },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, max: 1.0, title: { display: true, text: "F1 Score" } },
      },
      plugins: {
        legend: { position: "top" },
        tooltip: { mode: "index", intersect: false },
      },
    },
  });
}

function renderDynamicExtraFields(featureCols) {
  const wrap = document.getElementById("dynamic-extra-features");
  const fields = document.getElementById("extra-features-fields");
  fields.innerHTML = "";
  if (!featureCols || featureCols.length === 0) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  featureCols.slice(0, 8).forEach((col) => {
    const div = document.createElement("div");
    div.innerHTML = `
      <label class="field-label" for="extra-${col}">${col}</label>
      <input type="text" class="input extra-feature-input" id="extra-${col}" data-col="${col}" placeholder="Optional value" />
    `;
    fields.appendChild(div);
  });
}

function syncTagSelectors() {
  const sel = document.getElementById("predict-tag-select");
  if (state.activeTag === "external" && ![...sel.options].some((o) => o.value === "external")) {
    const opt = document.createElement("option");
    opt.value = "external";
    opt.textContent = "Uploaded Team Model";
    sel.prepend(opt);
  }
  sel.value = state.activeTag;
  updateActiveModelBadge();
}

function updateActiveModelBadge() {
  document.getElementById("active-model-badge").textContent = `Active: ${state.activeTag} (All 5 Models)`;
}

function bindStep3() {
  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("predict-text-input").value = btn.dataset.text;
    });
  });

  document.getElementById("predict-tag-select").addEventListener("change", (e) => {
    state.activeTag = e.target.value;
    state.activeModel = "best";
    updateActiveModelBadge();
  });

  document.getElementById("run-predict-btn").addEventListener("click", async () => {
    const text = document.getElementById("predict-text-input").value.trim();
    if (!text && state.extraFeatures.length === 0) {
      alert("Please enter a sentence first.");
      return;
    }

    const extra = {};
    document.querySelectorAll(".extra-feature-input").forEach((inp) => {
      if (inp.value.trim() !== "") {
        const num = Number(inp.value);
        extra[inp.dataset.col] = Number.isNaN(num) ? inp.value.trim() : num;
      }
    });

    const selectedModel = document.getElementById("predict-model-select").value;
    const tagVal = document.getElementById("predict-tag-select").value;
    const box = document.getElementById("all-models-results-box");
    const analyticsBox = document.getElementById("single-model-analytics");

    if (selectedModel === "all") {
      const res = await fetch("/predict/all-models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          extra_features: Object.keys(extra).length > 0 ? extra : null,
          dataset_tag: tagVal,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Prediction failed. Make sure models are trained.");
        return;
      }

      box.classList.remove("hidden");
      box.innerHTML = "";
      analyticsBox.classList.add("hidden");

      (data.models || []).forEach((m) => {
        const pct = (Number(m.confidence) * 100).toFixed(1);
        const isSarc = m.prediction === 1;
        const card = document.createElement("div");
        card.className = `result-box ${isSarc ? "sarcastic" : "non-sarcastic"}`;
        card.style.padding = "12px 16px";
        card.style.cursor = "pointer";
        card.title = "Click to view full analytics for " + m.model_used;
        card.innerHTML = `
          <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
            <strong>${m.model_used} <span class="card-desc" style="font-weight:400; font-size:0.78rem;">(click for analytics)</span></strong>
            <span class="badge ${isSarc ? "badge-warn" : "badge-ok"}">${m.label} (${pct}%)</span>
          </div>
          <div class="progress-track" style="margin-top:8px;">
            <div class="progress-fill" style="width:${pct}%; background:${isSarc ? "#DC2626" : "#16A34A"};"></div>
          </div>
        `;
        card.addEventListener("click", () => renderModelAnalytics(m.model_used, m.analytics));
        box.appendChild(card);
      });
    } else {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          extra_features: Object.keys(extra).length > 0 ? extra : null,
          dataset_tag: tagVal,
          model_name: selectedModel,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Prediction failed. Make sure models are trained.");
        return;
      }

      box.classList.remove("hidden");
      box.innerHTML = "";
      const pct = (Number(data.confidence) * 100).toFixed(1);
      const isSarc = data.prediction === 1;
      const card = document.createElement("div");
      card.className = `result-box ${isSarc ? "sarcastic" : "non-sarcastic"}`;
      card.style.padding = "14px 18px";
      card.innerHTML = `
        <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
          <strong style="font-size:1.1rem;">${data.model_used}</strong>
          <span class="badge ${isSarc ? "badge-warn" : "badge-ok"}">${data.label} (${pct}%)</span>
        </div>
        <p class="card-desc" style="margin-top:4px;">Mode: <span class="mono">${data.mode}</span></p>
        <div class="progress-track" style="margin-top:8px;">
          <div class="progress-fill" style="width:${pct}%; background:${isSarc ? "#DC2626" : "#16A34A"};"></div>
        </div>
      `;
      box.appendChild(card);
      renderModelAnalytics(data.model_used, data.analytics);
    }
  });

  document.getElementById("run-batch-btn").addEventListener("click", async () => {
    const inp = document.getElementById("batch-csv-input");
    if (!inp.files || inp.files.length === 0) {
      alert("Please choose a CSV file for batch prediction.");
      return;
    }
    const formData = new FormData();
    formData.append("file", inp.files[0]);
    formData.append("dataset_tag", document.getElementById("predict-tag-select").value);
    formData.append("model_name", state.activeModel);

    const res = await fetch("/api/batch-csv", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      alert(data.detail || "Batch prediction failed.");
      return;
    }

    state.batchResults = data.results || [];
    const sarcCount = state.batchResults.filter((r) => r.prediction === 1).length;
    const summary = document.getElementById("batch-summary");
    summary.classList.remove("hidden");
    summary.textContent = `Total: ${state.batchResults.length} | Sarcastic: ${sarcCount} | Non-Sarcastic: ${state.batchResults.length - sarcCount}`;

    const tbody = document.querySelector("#batch-table tbody");
    tbody.innerHTML = "";
    state.batchResults.slice(0, 50).forEach((r) => {
      const tr = document.createElement("tr");
      const badge =
        r.prediction === 1
          ? `<span class="badge badge-warn">Sarcastic</span>`
          : `<span class="badge badge-ok">Non-Sarcastic</span>`;
      tr.innerHTML = `
        <td>${String(r.text || "").slice(0, 80)}</td>
        <td>${badge}</td>
        <td class="mono">${(Number(r.confidence) * 100).toFixed(1)}%</td>
      `;
      tbody.appendChild(tr);
    });

    document.getElementById("batch-table-wrap").classList.remove("hidden");
    document.getElementById("download-batch-btn").classList.remove("hidden");
  });

  document.getElementById("download-batch-btn").addEventListener("click", () => {
    if (!state.batchResults.length) return;
    const modelNames = ["SVM", "XGBoost", "RandomForest", "GradientBoost", "DecisionTree"];
    const header = "text,best_prediction,best_label,best_confidence," + modelNames.map((m) => `${m}_label,${m}_conf`).join(",") + "\n";
    const lines = state.batchResults.map((r) => {
      const escaped = `"${String(r.text || "").replace(/"/g, '""')}"`;
      const mCols = modelNames.map((m) => {
        const mp = (r.models || {})[m];
        return mp ? `${mp.label},${mp.confidence}` : ",";
      }).join(",");
      return `${escaped},${r.prediction},${r.label},${r.confidence},${mCols}`;
    });
    const blob = new Blob([header + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "sarcasm_predictions_5models.csv";
    a.click();
    URL.revokeObjectURL(url);
  });
}

function renderModelAnalytics(modelName, an) {
  const panel = document.getElementById("single-model-analytics");
  if (!an || Object.keys(an).length === 0) {
    panel.classList.add("hidden");
    return;
  }
  panel.classList.remove("hidden");
  document.getElementById("analytics-title").textContent = `${modelName} — Full Analytics`;

  const badge = document.getElementById("analytics-overfit-badge");
  const isOk = an.overfit_status === "OK";
  badge.className = `badge ${isOk ? "badge-ok" : "badge-warn"}`;
  badge.textContent = isOk ? "SAFE (NO OVERFIT)" : "OVERFIT RISK";

  document.getElementById("an-test-f1").textContent = an.test_f1 != null ? Number(an.test_f1).toFixed(4) : "—";
  document.getElementById("an-test-acc").textContent = an.test_acc != null ? `${(Number(an.test_acc) * 100).toFixed(1)}%` : "—";
  document.getElementById("an-prec").textContent = an.test_precision != null ? Number(an.test_precision).toFixed(4) : "—";
  document.getElementById("an-rec").textContent = an.test_recall != null ? Number(an.test_recall).toFixed(4) : "—";
  document.getElementById("an-train-f1").textContent = an.train_f1 != null ? Number(an.train_f1).toFixed(4) : "—";
  document.getElementById("an-cv-f1").textContent = an.cv_f1 != null ? Number(an.cv_f1).toFixed(4) : "—";
  document.getElementById("an-auc").textContent = an.roc_auc != null ? Number(an.roc_auc).toFixed(4) : "—";
  document.getElementById("an-gap").textContent = an.overfit_gap != null ? Number(an.overfit_gap).toFixed(4) : "—";

  document.getElementById("cm-tn").textContent = an.tn != null ? `TN = ${an.tn}` : "—";
  document.getElementById("cm-fp").textContent = an.fp != null ? `FP = ${an.fp}` : "—";
  document.getElementById("cm-fn").textContent = an.fn != null ? `FN = ${an.fn}` : "—";
  document.getElementById("cm-tp").textContent = an.tp != null ? `TP = ${an.tp}` : "—";
}
