(function () {
  "use strict";

  const REPO_OWNER = "wb-in";
  const REPO_NAME = "HF_3d";
  const BRANCH = "main";
  const API_BASE = "https://api.github.com/repos/" + REPO_OWNER + "/" + REPO_NAME + "/contents/";
  const RAW_BASE = "https://raw.githubusercontent.com/" + REPO_OWNER + "/" + REPO_NAME + "/" + BRANCH + "/";
  const IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".webp"];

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
  let activeModel = null;
  let triedFallback = false;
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

  function detectEngine(stem) {
    const lower = (stem || "").toLowerCase();
    if (lower.endsWith("_sf3d") || lower.includes("-sf3d")) return "SF3D";
    if (lower.endsWith("_hunyuan") || lower.includes("hunyuan")) return "Hunyuan3D";
    if (lower.endsWith("_triposg") || lower.includes("triposg")) return "TripoSG";
    return "TripoSR";
  }

  function displayNameFor(stem) {
    let clean = stem || "";
    ["_sf3d", "_hunyuan", "_triposg"].forEach(function (suffix) {
      if (clean.toLowerCase().endsWith(suffix)) {
        clean = clean.slice(0, -suffix.length);
      }
    });
    return clean.replace(/[_-]+/g, " ").trim() || stem;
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
    activeModel = model;
    triedFallback = false;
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
      fallbackUrl: null,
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
        img.addEventListener("error", function () {
          if (model.thumbFallbackUrl && img.src !== model.thumbFallbackUrl) {
            img.src = model.thumbFallbackUrl;
          } else {
            thumb.textContent = "GLB";
          }
        });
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
    if (activeModel && activeModel.fallbackUrl && !triedFallback) {
      triedFallback = true;
      viewer.src = activeModel.fallbackUrl;
      downloadBtn.href = activeModel.fallbackUrl;
      return;
    }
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

  function findMatchingThumb(stem, inputMap) {
    const cands = [stem.toLowerCase()];
    ["_sf3d", "_hunyuan", "_triposg"].forEach(function (suffix) {
      if (stem.toLowerCase().endsWith(suffix)) {
        cands.push(stem.slice(0, -suffix.length).toLowerCase());
      }
    });
    for (let i = 0; i < cands.length; i++) {
      if (inputMap.has(cands[i])) return inputMap.get(cands[i]);
    }
    return null;
  }

  async function fetchLiveFromGitHub() {
    const [dlResp, inResp] = await Promise.all([
      fetch(API_BASE + "download?ref=" + BRANCH + "&t=" + Date.now(), { cache: "no-store" }),
      fetch(API_BASE + "input?ref=" + BRANCH + "&t=" + Date.now(), { cache: "no-store" }).catch(function () { return null; }),
    ]);

    if (!dlResp.ok) throw new Error("GitHub API HTTP " + dlResp.status);
    const dlItems = await dlResp.json();
    const inputMap = new Map();

    if (inResp && inResp.ok) {
      const inItems = await inResp.json();
      if (Array.isArray(inItems)) {
        inItems.forEach(function (item) {
          if (item.type !== "file") return;
          const dot = item.name.lastIndexOf(".");
          if (dot === -1) return;
          const ext = item.name.slice(dot).toLowerCase();
          if (IMAGE_EXTS.indexOf(ext) !== -1) {
            const stemKey = item.name.slice(0, dot).toLowerCase();
            inputMap.set(stemKey, item.name);
          }
        });
      }
    }

    const models = [];
    if (Array.isArray(dlItems)) {
      dlItems.forEach(function (item) {
        if (item.type !== "file" || !item.name.toLowerCase().endsWith(".glb")) return;
        const stem = item.name.slice(0, -4);
        const enc = encodeURIComponent(item.name);
        const thumbFile = findMatchingThumb(stem, inputMap);
        const encThumb = thumbFile ? encodeURIComponent(thumbFile) : null;
        models.push({
          id: item.name,
          filename: item.name,
          name: displayNameFor(stem),
          engine: detectEngine(stem),
          sizeBytes: item.size || 0,
          updatedAt: null,
          modelUrl: "download/" + enc,
          fallbackUrl: RAW_BASE + "download/" + enc,
          downloadUrl: RAW_BASE + "download/" + enc,
          thumbUrl: encThumb ? "input/" + encThumb : null,
          thumbFallbackUrl: encThumb ? RAW_BASE + "input/" + encThumb : null,
          githubUrl: item.html_url || ("https://github.com/" + REPO_OWNER + "/" + REPO_NAME + "/blob/" + BRANCH + "/download/" + enc),
        });
      });
    }
    models.sort(function (a, b) { return a.filename.localeCompare(b.filename); });
    return models;
  }

  async function init() {
    let loaded = false;

    // 1. Live GitHub download/ folder scan (always reflects latest .glb immediately!)
    try {
      allModels = await fetchLiveFromGitHub();
      loaded = true;
      updatedAtEl.textContent = "Synced live from GitHub download/";
    } catch (_err) {
      // Fallback to static download/models.json if GitHub API rate-limits
    }

    // 2. Fallback manifest
    if (!loaded) {
      try {
        const resp = await fetch("download/models.json?t=" + Date.now(), { cache: "no-store" });
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        const manifest = await resp.json();
        allModels = Array.isArray(manifest.models) ? manifest.models : [];
        updatedAtEl.textContent = "Loaded from download/models.json";
        loaded = true;
      } catch (err) {
        updatedAtEl.textContent = "Could not load download/ listing (" + err.message + ")";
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
  }

  init();
})();
