(function () {
  "use strict";

  const viewer = document.getElementById("modelViewer");
  const stage = document.getElementById("stage");
  const emptyStage = document.getElementById("emptyStage");
  const dropHint = document.getElementById("dropHint");
  const loadingBadge = document.getElementById("loadingBadge");
  const errorBanner = document.getElementById("errorBanner");
  const sourceOverlay = document.getElementById("sourceOverlay");
  const sourceOverlayImg = document.getElementById("sourceOverlayImg");

  const selectedName = document.getElementById("selectedName");
  const selectedEngine = document.getElementById("selectedEngine");
  const selectedDetails = document.getElementById("selectedDetails");
  const downloadBtn = document.getElementById("downloadBtn");
  const githubLink = document.getElementById("githubLink");

  const toggleRotateBtn = document.getElementById("toggleRotateBtn");
  const resetViewBtn = document.getElementById("resetViewBtn");
  const toggleSourceBtn = document.getElementById("toggleSourceBtn");
  const exposureSlider = document.getElementById("exposureSlider");

  const searchInput = document.getElementById("searchInput");
  const filterPills = document.getElementById("filterPills");
  const modelList = document.getElementById("modelList");
  const modelCount = document.getElementById("modelCount");
  const updatedAtEl = document.getElementById("updatedAt");
  const localFileInput = document.getElementById("localFileInput");

  let allModels = [];
  let activeId = null;
  let activeFilter = "all";
  let showSource = false;
  let localObjectUrl = null;

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  function formatDate(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function badgeClass(engine) {
    const e = (engine || "").toLowerCase();
    if (e === "sf3d") return "badge sf3d";
    if (e === "hunyuan3d") return "badge hunyuan3d";
    if (e === "local") return "badge local";
    return "badge";
  }

  function applySourceOverlay(thumbUrl) {
    if (thumbUrl) {
      toggleSourceBtn.classList.remove("hidden");
      sourceOverlayImg.src = thumbUrl;
      sourceOverlay.classList.toggle("hidden", !showSource);
      toggleSourceBtn.classList.toggle("active", showSource);
    } else {
      toggleSourceBtn.classList.add("hidden");
      sourceOverlay.classList.add("hidden");
      sourceOverlayImg.src = "";
    }
  }

  function selectModel(model) {
    clearError();
    activeId = model.id;
    emptyStage.classList.add("hidden");
    loadingBadge.classList.remove("hidden");

    viewer.src = model.modelUrl;
    viewer.alt = model.name + " 3D model preview";

    selectedName.textContent = model.name;
    selectedEngine.textContent = model.engine || "GLB";
    selectedEngine.className = badgeClass(model.engine);

    const parts = [model.filename];
    const sz = formatBytes(model.sizeBytes);
    if (sz) parts.push(sz);
    const dt = formatDate(model.updatedAt);
    if (dt) parts.push(dt);
    selectedDetails.textContent = parts.join(" · ");

    downloadBtn.href = model.downloadUrl;
    downloadBtn.download = model.filename;
    downloadBtn.textContent = sz ? "Download .glb (" + sz + ")" : "Download .glb";
    downloadBtn.classList.remove("disabled");
    downloadBtn.setAttribute("aria-disabled", "false");

    if (model.githubUrl) {
      githubLink.href = model.githubUrl;
      githubLink.classList.remove("hidden");
    } else {
      githubLink.classList.add("hidden");
    }

    applySourceOverlay(model.thumbUrl || null);
    renderList();

    if (history.replaceState && !model.isLocal) {
      const url = new URL(window.location.href);
      url.searchParams.set("model", model.filename);
      history.replaceState(null, "", url.toString());
    }
  }

  function loadLocalFile(file) {
    if (!file) return;
    if (localObjectUrl) {
      URL.revokeObjectURL(localObjectUrl);
    }
    localObjectUrl = URL.createObjectURL(file);
    selectModel({
      id: "__local__" + file.name,
      filename: file.name,
      name: file.name.replace(/\.(glb|gltf)$/i, ""),
      engine: "Local",
      sizeBytes: file.size,
      updatedAt: new Date(file.lastModified || Date.now()).toISOString(),
      modelUrl: localObjectUrl,
      downloadUrl: localObjectUrl,
      thumbUrl: null,
      githubUrl: null,
      isLocal: true,
    });
  }

  function filteredModels() {
    const q = (searchInput.value || "").trim().toLowerCase();
    return allModels.filter(function (m) {
      const matchesFilter =
        activeFilter === "all" ||
        (activeFilter === "Other"
          ? m.engine !== "TripoSR" && m.engine !== "SF3D"
          : m.engine === activeFilter);
      const matchesQuery =
        !q ||
        (m.name || "").toLowerCase().includes(q) ||
        (m.filename || "").toLowerCase().includes(q) ||
        (m.engine || "").toLowerCase().includes(q);
      return matchesFilter && matchesQuery;
    });
  }

  function renderList() {
    const list = filteredModels();
    modelCount.textContent = String(allModels.length);
    modelList.textContent = "";

    if (list.length === 0) {
      const empty = document.createElement("div");
      empty.className = "list-empty";
      empty.textContent =
        allModels.length === 0
          ? "No generated .glb files yet. Upload a PNG to input/ on GitHub to build your first model."
          : "No models match your search or filter.";
      modelList.appendChild(empty);
      return;
    }

    list.forEach(function (model) {
      const card = document.createElement("div");
      card.className = "model-card" + (model.id === activeId ? " active" : "");
      card.setAttribute("role", "button");
      card.setAttribute("tabindex", "0");

      const thumb = document.createElement("div");
      thumb.className = "card-thumb";
      if (model.thumbUrl) {
        const img = document.createElement("img");
        img.src = model.thumbUrl;
        img.alt = model.name;
        img.loading = "lazy";
        thumb.appendChild(img);
      } else {
        thumb.textContent = "GLB";
      }

      const body = document.createElement("div");
      body.className = "card-body";

      const title = document.createElement("div");
      title.className = "card-title";
      title.textContent = model.name;

      const meta = document.createElement("div");
      meta.className = "card-meta";

      const b = document.createElement("span");
      b.className = badgeClass(model.engine);
      b.textContent = model.engine || "GLB";
      meta.appendChild(b);

      const sz = formatBytes(model.sizeBytes);
      if (sz) {
        const s = document.createElement("span");
        s.textContent = sz;
        meta.appendChild(s);
      }

      body.appendChild(title);
      body.appendChild(meta);

      const dl = document.createElement("a");
      dl.className = "card-dl";
      dl.href = model.downloadUrl;
      dl.download = model.filename;
      dl.title = "Download " + model.filename;
      dl.setAttribute("aria-label", "Download " + model.filename);
      dl.textContent = "↓";
      dl.addEventListener("click", function (ev) {
        ev.stopPropagation();
      });

      card.appendChild(thumb);
      card.appendChild(body);
      card.appendChild(dl);

      card.addEventListener("click", function () {
        selectModel(model);
      });
      card.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectModel(model);
        }
      });

      modelList.appendChild(card);
    });
  }

  viewer.addEventListener("load", function () {
    loadingBadge.classList.add("hidden");
    clearError();
  });

  viewer.addEventListener("error", function () {
    loadingBadge.classList.add("hidden");
    showError("Could not load this 3D model file. Try downloading it directly or checking the file in GitHub.");
  });

  toggleRotateBtn.addEventListener("click", function () {
    const enabled = viewer.hasAttribute("auto-rotate");
    if (enabled) {
      viewer.removeAttribute("auto-rotate");
      toggleRotateBtn.classList.remove("active");
    } else {
      viewer.setAttribute("auto-rotate", "");
      toggleRotateBtn.classList.add("active");
    }
  });

  resetViewBtn.addEventListener("click", function () {
    if (typeof viewer.resetTurntableRotation === "function") {
      viewer.resetTurntableRotation();
    }
    viewer.cameraOrbit = "auto auto auto";
    viewer.fieldOfView = "auto";
    if (typeof viewer.jumpCameraToGoal === "function") {
      viewer.jumpCameraToGoal();
    }
  });

  toggleSourceBtn.addEventListener("click", function () {
    showSource = !showSource;
    toggleSourceBtn.classList.toggle("active", showSource);
    sourceOverlay.classList.toggle("hidden", !showSource);
  });

  exposureSlider.addEventListener("input", function () {
    viewer.setAttribute("exposure", exposureSlider.value);
  });

  document.querySelectorAll(".swatch").forEach(function (btn) {
    btn.addEventListener("click", function () {
      stage.classList.remove("bg-dark", "bg-studio", "bg-light");
      stage.classList.add(btn.dataset.bg);
      document.querySelectorAll(".swatch").forEach(function (s) {
        s.classList.toggle("active", s === btn);
      });
    });
  });

  searchInput.addEventListener("input", renderList);

  filterPills.querySelectorAll(".filter-pill").forEach(function (pill) {
    pill.addEventListener("click", function () {
      activeFilter = pill.dataset.filter;
      filterPills.querySelectorAll(".filter-pill").forEach(function (p) {
        p.classList.toggle("active", p === pill);
      });
      renderList();
    });
  });

  localFileInput.addEventListener("change", function () {
    if (localFileInput.files && localFileInput.files[0]) {
      loadLocalFile(localFileInput.files[0]);
      localFileInput.value = "";
    }
  });

  ["dragenter", "dragover"].forEach(function (evtName) {
    stage.addEventListener(evtName, function (ev) {
      ev.preventDefault();
      dropHint.classList.remove("hidden");
    });
  });
  ["dragleave", "drop"].forEach(function (evtName) {
    stage.addEventListener(evtName, function (ev) {
      ev.preventDefault();
      dropHint.classList.add("hidden");
    });
  });
  stage.addEventListener("drop", function (ev) {
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file && /\.(glb|gltf)$/i.test(file.name)) {
      loadLocalFile(file);
    } else if (file) {
      showError("Please drop a .glb or .gltf 3D model file.");
    }
  });

  async function init() {
    try {
      const resp = await fetch("models.json?t=" + Date.now(), { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const manifest = await resp.json();
      allModels = Array.isArray(manifest.models) ? manifest.models : [];

      if (manifest.generatedAt) {
        const dt = new Date(manifest.generatedAt);
        if (!Number.isNaN(dt.getTime())) {
          updatedAtEl.textContent = "Catalog updated " + dt.toLocaleString();
        }
      }

      renderList();

      if (allModels.length > 0) {
        const requested = new URL(window.location.href).searchParams.get("model");
        const initial =
          (requested && allModels.find(function (m) { return m.filename === requested; })) ||
          allModels[0];
        selectModel(initial);
      }
    } catch (err) {
      renderList();
      updatedAtEl.textContent = "Could not load models.json (" + err.message + ")";
    }
  }

  init();
})();
