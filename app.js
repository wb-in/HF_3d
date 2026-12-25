(function () {
  "use strict";

  const API = window.HF3D_API;
  const IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".webp"];

  // Viewer & controls
  const viewer = document.getElementById("modelViewer");
  const stage = document.getElementById("stage");
  const emptyStage = document.getElementById("emptyStage");
  const dropHint = document.getElementById("dropHint");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const loadingText = document.getElementById("loadingText");
  const loadingPct = document.getElementById("loadingPct");
  const loadingBar = document.getElementById("loadingBar");
  const errorBanner = document.getElementById("errorBanner");
  const sourceOverlay = document.getElementById("sourceOverlay");
  const sourceOverlayImg = document.getElementById("sourceOverlayImg");

  const selectedName = document.getElementById("selectedName");
  const selectedEngine = document.getElementById("selectedEngine");
  const selectedDetails = document.getElementById("selectedDetails");
  const downloadBtn = document.getElementById("downloadBtn");
  const githubLink = document.getElementById("githubLink");
  const deleteSelectedBtn = document.getElementById("deleteSelectedBtn");

  const toggleRotateBtn = document.getElementById("toggleRotateBtn");
  const resetViewBtn = document.getElementById("resetViewBtn");
  const toggleSourceBtn = document.getElementById("toggleSourceBtn");
  const exposureSlider = document.getElementById("exposureSlider");

  // Header & token
  const connectTokenBtn = document.getElementById("connectTokenBtn");
  const tokenDot = document.getElementById("tokenDot");
  const tokenLabel = document.getElementById("tokenLabel");
  const localFileInput = document.getElementById("localFileInput");
  const openUploadBtn = document.getElementById("openUploadBtn");
  const emptyUploadBtn = document.getElementById("emptyUploadBtn");
  const inputsUploadBtn = document.getElementById("inputsUploadBtn");

  // Jobs strip & sidebar
  const jobsStrip = document.getElementById("jobsStrip");
  const jobsList = document.getElementById("jobsList");
  const historyJobsList = document.getElementById("historyJobsList");
  const inputsList = document.getElementById("inputsList");
  const modelList = document.getElementById("modelList");
  const modelCount = document.getElementById("modelCount");
  const activeJobsCount = document.getElementById("activeJobsCount");
  const inputCount = document.getElementById("inputCount");
  const searchInput = document.getElementById("searchInput");
  const filterPills = document.getElementById("filterPills");
  const refreshBtn = document.getElementById("refreshBtn");
  const refreshJobsBtn = document.getElementById("refreshJobsBtn");
  const updatedAtEl = document.getElementById("updatedAt");

  // Upload modal
  const uploadModal = document.getElementById("uploadModal");
  const uploadAuthWarning = document.getElementById("uploadAuthWarning");
  const uploadConnectBtn = document.getElementById("uploadConnectBtn");
  const imageDropZone = document.getElementById("imageDropZone");
  const imageFileInput = document.getElementById("imageFileInput");
  const uploadPreviewImg = document.getElementById("uploadPreviewImg");
  const uploadDropPrompt = document.getElementById("uploadDropPrompt");
  const uploadFileMeta = document.getElementById("uploadFileMeta");
  const modelNameInput = document.getElementById("modelNameInput");
  const sf3dOptionsRow = document.getElementById("sf3dOptionsRow");
  const sf3dTexRes = document.getElementById("sf3dTexRes");
  const sf3dRemesh = document.getElementById("sf3dRemesh");
  const sf3dColorBoost = document.getElementById("sf3dColorBoost");
  const removeBgChk = document.getElementById("removeBgChk");
  const uploadProgressWrap = document.getElementById("uploadProgressWrap");
  const uploadProgressLabel = document.getElementById("uploadProgressLabel");
  const uploadProgressPct = document.getElementById("uploadProgressPct");
  const uploadProgressBar = document.getElementById("uploadProgressBar");
  const uploadError = document.getElementById("uploadError");
  const startGenerateBtn = document.getElementById("startGenerateBtn");

  // Token modal
  const tokenModal = document.getElementById("tokenModal");
  const connectedBox = document.getElementById("connectedBox");
  const connectedAvatar = document.getElementById("connectedAvatar");
  const connectedUser = document.getElementById("connectedUser");
  const connectedPerms = document.getElementById("connectedPerms");
  const disconnectTokenBtn = document.getElementById("disconnectTokenBtn");
  const tokenInput = document.getElementById("tokenInput");
  const rememberTokenChk = document.getElementById("rememberTokenChk");
  const tokenError = document.getElementById("tokenError");
  const saveTokenBtn = document.getElementById("saveTokenBtn");

  // Delete modal
  const deleteModal = document.getElementById("deleteModal");
  const deleteFilename = document.getElementById("deleteFilename");
  const deleteSourceRow = document.getElementById("deleteSourceRow");
  const deleteSourceChk = document.getElementById("deleteSourceChk");
  const deleteSourceName = document.getElementById("deleteSourceName");
  const deleteError = document.getElementById("deleteError");
  const confirmDeleteBtn = document.getElementById("confirmDeleteBtn");
  const toastStack = document.getElementById("toastStack");

  // State
  let allModels = [];
  let allInputs = [];
  let activeId = null;
  let activeModel = null;
  let pendingDeleteModel = null;
  let selectedUploadFile = null;
  let uploadPreviewUrl = null;
  let triedFallback = false;
  let activeFilter = "all";
  let showSource = false;
  let localObjectUrl = null;
  let authUser = null;
  let pollTimer = null;
  let previousRunStates = new Map();

  function toast(msg, kind) {
    const el = document.createElement("div");
    el.className = "toast" + (kind ? " " + kind : "");
    el.textContent = msg;
    toastStack.appendChild(el);
    setTimeout(function () { el.remove(); }, 4500);
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  function formatElapsed(startIso, endIso) {
    const start = new Date(startIso).getTime();
    const end = endIso ? new Date(endIso).getTime() : Date.now();
    if (Number.isNaN(start) || end < start) return "";
    const secs = Math.floor((end - start) / 1000);
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return m > 0 ? m + "m " + String(s).padStart(2, "0") + "s" : s + "s";
  }

  function sanitizeStem(raw) {
    return (raw || "")
      .toLowerCase()
      .replace(/\.[a-z0-9]+$/i, "")
      .replace(/[^a-z0-9_-]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 44);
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
      if (clean.toLowerCase().endsWith(suffix)) clean = clean.slice(0, -suffix.length);
    });
    return clean.replace(/[_-]+/g, " ").trim() || stem;
  }

  function badgeClass(engine) {
    const e = (engine || "").toLowerCase();
    if (e === "sf3d") return "badge sf3d";
    if (e === "hunyuan3d") return "badge hunyuan3d";
    if (e === "local") return "badge local";
    return "badge";
  }

  function openModal(el) { el.classList.remove("hidden"); }
  function closeModal(el) { el.classList.add("hidden"); }

  document.querySelectorAll("[data-close]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      const target = document.getElementById(btn.dataset.close);
      if (target) closeModal(target);
    });
  });

  [uploadModal, tokenModal, deleteModal].forEach(function (backdrop) {
    backdrop.addEventListener("click", function (ev) {
      if (ev.target === backdrop) closeModal(backdrop);
    });
  });

  // Tabs
  document.querySelectorAll(".tab-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      const tab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach(function (b) { b.classList.toggle("active", b === btn); });
      document.getElementById("tabModels").classList.toggle("active", tab === "models");
      document.getElementById("tabJobs").classList.toggle("active", tab === "jobs");
      document.getElementById("tabInputs").classList.toggle("active", tab === "inputs");
    });
  });

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function updateAuthUI() {
    if (authUser) {
      tokenDot.className = "status-dot online";
      tokenLabel.textContent = "@" + authUser.login;
      connectedBox.classList.remove("hidden");
      connectedAvatar.src = authUser.avatarUrl || "";
      connectedUser.textContent = "@" + authUser.login;
      connectedPerms.textContent = authUser.canPush ? "Push & Actions enabled" : "Read-only token (needs Contents write)";
      uploadAuthWarning.classList.add("hidden");
    } else {
      tokenDot.className = "status-dot offline";
      tokenLabel.textContent = "Connect GitHub";
      connectedBox.classList.add("hidden");
      uploadAuthWarning.classList.remove("hidden");
    }
    updateGenerateBtnState();
    renderModelsList();
    renderInputsList();
  }

  async function hydrateAuth() {
    if (!API.getToken()) {
      authUser = null;
      updateAuthUI();
      return;
    }
    try {
      authUser = await API.verifyToken();
    } catch (_err) {
      authUser = null;
    }
    updateAuthUI();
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

    loadingText.textContent = "Loading 3D mesh…";
    loadingPct.textContent = "0%";
    loadingBar.style.width = "0%";
    loadingOverlay.classList.remove("hidden");

    viewer.src = model.modelUrl;
    viewer.alt = model.name + " 3D model preview";

    selectedName.textContent = model.name;
    selectedEngine.textContent = model.engine || "GLB";
    selectedEngine.className = badgeClass(model.engine);

    const parts = [model.filename];
    const sz = formatBytes(model.sizeBytes);
    if (sz) parts.push(sz);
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

    deleteSelectedBtn.classList.toggle("hidden", Boolean(model.isLocal));
    applySourceOverlay(model.thumbUrl || null);
    renderModelsList();

    if (history.replaceState && !model.isLocal) {
      const url = new URL(window.location.href);
      url.searchParams.set("model", model.filename);
      history.replaceState(null, "", url.toString());
    }
  }

  function clearSelectedStage() {
    activeId = null;
    activeModel = null;
    viewer.removeAttribute("src");
    emptyStage.classList.remove("hidden");
    loadingOverlay.classList.add("hidden");
    selectedName.textContent = "Waiting for models";
    selectedEngine.classList.add("hidden");
    selectedDetails.textContent = "Drag to orbit · Scroll / pinch to zoom";
    downloadBtn.classList.add("disabled");
    downloadBtn.textContent = "Download .glb";
    githubLink.classList.add("hidden");
    deleteSelectedBtn.classList.add("hidden");
    applySourceOverlay(null);
  }

  function loadLocalFile(file) {
    if (!file) return;
    if (localObjectUrl) URL.revokeObjectURL(localObjectUrl);
    localObjectUrl = URL.createObjectURL(file);
    selectModel({
      id: "__local__" + file.name,
      filename: file.name,
      name: file.name.replace(/\.(glb|gltf)$/i, ""),
      engine: "Local",
      sizeBytes: file.size,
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
      const okFilter =
        activeFilter === "all" ||
        (activeFilter === "Other" ? m.engine !== "TripoSR" && m.engine !== "SF3D" : m.engine === activeFilter);
      const okQuery =
        !q ||
        m.name.toLowerCase().includes(q) ||
        m.filename.toLowerCase().includes(q) ||
        m.engine.toLowerCase().includes(q);
      return okFilter && okQuery;
    });
  }

  function renderModelsList() {
    const list = filteredModels();
    modelCount.textContent = String(allModels.length);
    modelList.textContent = "";

    if (list.length === 0) {
      const empty = document.createElement("div");
      empty.className = "list-empty";
      empty.textContent = allModels.length === 0
        ? "No .glb models yet. Click + New 3D Model to upload an image."
        : "No models match your search.";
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
      const badge = document.createElement("span");
      badge.className = badgeClass(model.engine);
      badge.textContent = model.engine;
      meta.appendChild(badge);
      const sz = formatBytes(model.sizeBytes);
      if (sz) {
        const s = document.createElement("span");
        s.textContent = sz;
        meta.appendChild(s);
      }
      body.appendChild(title);
      body.appendChild(meta);

      const actions = document.createElement("div");
      actions.className = "card-actions";

      const dl = document.createElement("a");
      dl.className = "card-icon-btn";
      dl.href = model.downloadUrl;
      dl.download = model.filename;
      dl.title = "Download " + model.filename;
      dl.setAttribute("aria-label", "Download " + model.filename);
      dl.textContent = "↓";
      dl.addEventListener("click", function (ev) { ev.stopPropagation(); });
      actions.appendChild(dl);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "card-icon-btn del";
      delBtn.title = "Delete " + model.filename;
      delBtn.setAttribute("aria-label", "Delete " + model.filename);
      delBtn.textContent = "✕";
      delBtn.addEventListener("click", function (ev) {
        ev.stopPropagation();
        promptDelete(model);
      });
      actions.appendChild(delBtn);

      card.appendChild(thumb);
      card.appendChild(body);
      card.appendChild(actions);

      card.addEventListener("click", function () { selectModel(model); });
      card.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectModel(model);
        }
      });

      modelList.appendChild(card);
    });
  }

  function renderInputsList() {
    inputCount.textContent = String(allInputs.length);
    inputsList.textContent = "";

    if (allInputs.length === 0) {
      const empty = document.createElement("div");
      empty.className = "list-empty";
      empty.textContent = "No source images in input/ yet.";
      inputsList.appendChild(empty);
      return;
    }

    allInputs.forEach(function (inp) {
      const card = document.createElement("div");
      card.className = "input-card";

      const thumb = document.createElement("div");
      thumb.className = "card-thumb";
      const img = document.createElement("img");
      img.src = inp.thumbUrl;
      img.alt = inp.name;
      img.loading = "lazy";
      thumb.appendChild(img);

      const body = document.createElement("div");
      body.className = "card-body";
      const title = document.createElement("div");
      title.className = "card-title";
      title.textContent = inp.name;
      const meta = document.createElement("div");
      meta.className = "card-meta";
      meta.textContent = formatBytes(inp.size);
      body.appendChild(title);
      body.appendChild(meta);

      const actions = document.createElement("div");
      actions.className = "card-actions";

      const sf3dBtn = document.createElement("button");
      sf3dBtn.type = "button";
      sf3dBtn.className = "mini-btn";
      sf3dBtn.textContent = "Run SF3D";
      sf3dBtn.title = "Generate textured SF3D .glb from " + inp.name;
      sf3dBtn.addEventListener("click", function () { triggerSf3d(false); });
      actions.appendChild(sf3dBtn);

      const tripoBtn = document.createElement("button");
      tripoBtn.type = "button";
      tripoBtn.className = "mini-btn";
      tripoBtn.textContent = "TripoSR";
      tripoBtn.title = "Run TripoSR CPU workflow";
      tripoBtn.addEventListener("click", function () { triggerTripoSr(); });
      actions.appendChild(tripoBtn);

      card.appendChild(thumb);
      card.appendChild(body);
      card.appendChild(actions);
      inputsList.appendChild(card);
    });
  }

  async function triggerSf3d(forceRebuild) {
    if (!authUser) {
      openModal(tokenModal);
      toast("Connect your GitHub token to run SF3D.", "error");
      return;
    }
    try {
      await API.dispatchWorkflow("local-cpu-sf3d.yml", {
        texture_resolution: sf3dTexRes.value || "512",
        remesh_option: sf3dRemesh.value || "none",
        color_saturation: (sf3dColorBoost && sf3dColorBoost.value) || "1.45",
        remove_bg: !removeBgChk || removeBgChk.checked ? "true" : "false",
        force_rebuild: forceRebuild ? "true" : "false",
        cache_only: "false",
      });
      toast("Started SF3D generation job!", "success");
      setTimeout(refreshJobs, 3000);
    } catch (err) {
      toast("Failed to start SF3D: " + err.message, "error");
    }
  }

  async function triggerTripoSr() {
    if (!authUser) {
      openModal(tokenModal);
      toast("Connect your GitHub token to run TripoSR.", "error");
      return;
    }
    try {
      await API.dispatchWorkflow("local-cpu-3d.yml", {
        mc_resolution: "192",
        remove_bg: !removeBgChk || removeBgChk.checked ? "true" : "false",
        simplify_mesh: "true",
        target_faces: "20000",
        force_rebuild: "false",
        cache_only: "false",
      });
      toast("Started TripoSR generation job!", "success");
      setTimeout(refreshJobs, 3000);
    } catch (err) {
      toast("Failed to start TripoSR: " + err.message, "error");
    }
  }

  function findMatchingThumb(stem, inputMap) {
    const cands = [stem.toLowerCase()];
    ["_sf3d", "_hunyuan", "_triposg"].forEach(function (suffix) {
      if (stem.toLowerCase().endsWith(suffix)) cands.push(stem.slice(0, -suffix.length).toLowerCase());
    });
    for (let i = 0; i < cands.length; i++) {
      if (inputMap.has(cands[i])) return inputMap.get(cands[i]);
    }
    return null;
  }

  async function refreshLibrary(selectFilename) {
    let loaded = false;
    try {
      const [dlItems, inItems] = await Promise.all([
        API.listFolder("download"),
        API.listFolder("input").catch(function () { return []; }),
      ]);

      const inputMap = new Map();
      const inputs = [];
      if (Array.isArray(inItems)) {
        inItems.forEach(function (item) {
          if (item.type !== "file") return;
          const dot = item.name.lastIndexOf(".");
          if (dot === -1) return;
          const ext = item.name.slice(dot).toLowerCase();
          if (IMAGE_EXTS.indexOf(ext) !== -1) {
            inputMap.set(item.name.slice(0, dot).toLowerCase(), item.name);
            inputs.push({
              name: item.name,
              path: "input/" + item.name,
              size: item.size || 0,
              thumbUrl: API.RAW + "input/" + encodeURIComponent(item.name),
            });
          }
        });
      }
      allInputs = inputs;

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
            path: "download/" + item.name,
            name: displayNameFor(stem),
            engine: detectEngine(stem),
            sizeBytes: item.size || 0,
            modelUrl: "download/" + enc + (item.sha ? "?v=" + item.sha.slice(0, 8) : ""),
            fallbackUrl: API.RAW + "download/" + enc + (item.sha ? "?v=" + item.sha.slice(0, 8) : ""),
            downloadUrl: API.RAW + "download/" + enc + (item.sha ? "?v=" + item.sha.slice(0, 8) : ""),
            thumbFile: thumbFile,
            thumbUrl: encThumb ? "input/" + encThumb : null,
            thumbFallbackUrl: encThumb ? API.RAW + "input/" + encThumb : null,
            githubUrl: item.html_url || ("https://github.com/" + API.OWNER + "/" + API.NAME + "/blob/" + API.BRANCH + "/download/" + enc),
          });
        });
      }
      models.sort(function (a, b) { return a.filename.localeCompare(b.filename); });
      allModels = models;
      loaded = true;
      updatedAtEl.textContent = "Synced live " + new Date().toLocaleTimeString();
    } catch (_err) {
      // Fallback manifest if API rate-limits
    }

    if (!loaded) {
      try {
        const resp = await fetch("download/models.json?t=" + Date.now(), { cache: "no-store" });
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        const manifest = await resp.json();
        allModels = Array.isArray(manifest.models) ? manifest.models : [];
        updatedAtEl.textContent = "Loaded from cached manifest";
      } catch (err) {
        updatedAtEl.textContent = "Refresh failed (" + err.message + ")";
      }
    }

    renderModelsList();
    renderInputsList();

    if (allModels.length === 0) {
      if (!activeModel || !activeModel.isLocal) clearSelectedStage();
      return;
    }

    if (selectFilename) {
      const target = allModels.find(function (m) { return m.filename === selectFilename; });
      if (target) { selectModel(target); return; }
    }

    if (!activeModel || (!activeModel.isLocal && !allModels.some(function (m) { return m.id === activeId; }))) {
      const fromUrl = new URL(window.location.href).searchParams.get("model");
      const pick = (fromUrl && allModels.find(function (m) { return m.filename === fromUrl; })) || allModels[0];
      selectModel(pick);
    }
  }

  function computeRunProgress(run, jobs) {
    if (run.status === "completed") {
      return {
        pct: 100,
        label: run.conclusion === "success" ? "Finished" : (run.conclusion || "Ended"),
      };
    }
    if (run.status === "queued" || !jobs || jobs.length === 0) {
      return { pct: 5, label: "Waiting for GitHub runner…" };
    }
    let totalSteps = 0;
    let score = 0;
    let currentStep = "Starting…";
    jobs.forEach(function (j) {
      const steps = Array.isArray(j.steps) ? j.steps : [];
      steps.forEach(function (s) {
        totalSteps += 1;
        if (s.status === "completed") {
          score += 1;
        } else if (s.status === "in_progress") {
          score += 0.5;
          currentStep = s.name;
        }
      });
    });
    if (totalSteps === 0) return { pct: 10, label: "Preparing job…" };
    const pct = Math.max(8, Math.min(96, Math.round((score / totalSteps) * 100)));
    return { pct: pct, label: currentStep };
  }

  async function refreshJobs() {
    let runs = [];
    try {
      runs = await API.listRuns(10);
    } catch (_err) {
      return;
    }

    // Filter out GitHub's background Pages deploy noise from the active 3D generation banner
    const activeRuns = runs.filter(function (r) {
      return r.status !== "completed" && r.name !== "pages build and deployment";
    });

    const jobDetails = await Promise.all(
      activeRuns.map(function (r) {
        return API.listJobs(r.id).catch(function () { return []; });
      })
    );

    // Detect completion transitions and auto-refresh models!
    let newlyCompleted = false;
    runs.forEach(function (r) {
      const prev = previousRunStates.get(r.id);
      if (prev && prev !== "completed" && r.status === "completed" && r.name !== "pages build and deployment") {
        if (r.conclusion === "success") {
          newlyCompleted = true;
          toast(r.name + " finished! Refreshing 3D models…", "success");
        } else {
          toast(r.name + " ended with: " + r.conclusion, "error");
        }
      }
      previousRunStates.set(r.id, r.status);
    });
    if (newlyCompleted) {
      refreshLibrary();
    }

    activeJobsCount.textContent = String(activeRuns.length);
    jobsList.textContent = "";
    jobsStrip.classList.toggle("hidden", activeRuns.length === 0);

    activeRuns.forEach(function (run, idx) {
      const info = computeRunProgress(run, jobDetails[idx]);
      const card = document.createElement("div");
      card.className = "job-banner";

      const head = document.createElement("div");
      head.className = "job-banner-head";
      const title = document.createElement("div");
      title.className = "job-banner-title";
      const sp = document.createElement("span");
      sp.className = "spinner";
      title.appendChild(sp);
      const tTxt = document.createElement("span");
      tTxt.textContent = run.name;
      title.appendChild(tTxt);

      const right = document.createElement("div");
      right.style.display = "flex";
      right.style.gap = "6px";
      const logLink = document.createElement("a");
      logLink.className = "mini-btn";
      logLink.href = run.html_url;
      logLink.target = "_blank";
      logLink.rel = "noopener";
      logLink.textContent = "Logs";
      right.appendChild(logLink);

      if (authUser) {
        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.className = "mini-btn danger";
        cancelBtn.textContent = "Cancel";
        cancelBtn.addEventListener("click", async function () {
          try {
            await API.cancelRun(run.id);
            toast("Cancelling " + run.name + "…");
            setTimeout(refreshJobs, 3000);
          } catch (err) {
            toast("Cancel failed: " + err.message, "error");
          }
        });
        right.appendChild(cancelBtn);
      }

      head.appendChild(title);
      head.appendChild(right);

      const meta = document.createElement("div");
      meta.className = "job-banner-meta";
      const stepEl = document.createElement("span");
      stepEl.className = "job-step-name";
      const elapsed = formatElapsed(run.run_started_at || run.created_at);
      stepEl.textContent = info.label + (elapsed ? " · " + elapsed : "");
      const pctEl = document.createElement("span");
      pctEl.className = "job-pct";
      pctEl.textContent = info.pct + "%";
      meta.appendChild(stepEl);
      meta.appendChild(pctEl);

      const track = document.createElement("div");
      track.className = "progress-track";
      const fill = document.createElement("div");
      fill.className = "progress-fill";
      fill.style.width = info.pct + "%";
      track.appendChild(fill);

      card.appendChild(head);
      card.appendChild(meta);
      card.appendChild(track);
      jobsList.appendChild(card);
    });

    // Render recent history in Jobs tab
    historyJobsList.textContent = "";
    const relevant = runs.filter(function (r) { return r.name !== "pages build and deployment"; }).slice(0, 8);
    if (relevant.length === 0) {
      const empty = document.createElement("div");
      empty.className = "list-empty";
      empty.textContent = "No 3D generation runs yet.";
      historyJobsList.appendChild(empty);
    } else {
      relevant.forEach(function (run) {
        const card = document.createElement("div");
        card.className = "job-card";

        const top = document.createElement("div");
        top.className = "job-card-top";
        const nm = document.createElement("span");
        nm.className = "job-card-name";
        nm.textContent = run.name;
        const b = document.createElement("span");
        if (run.status !== "completed") {
          b.className = "badge running";
          b.textContent = run.status;
        } else if (run.conclusion === "success") {
          b.className = "badge success";
          b.textContent = "100% done";
        } else {
          b.className = "badge failure";
          b.textContent = run.conclusion || "failed";
        }
        top.appendChild(nm);
        top.appendChild(b);

        const sub = document.createElement("div");
        sub.className = "job-card-sub";
        const when = document.createElement("span");
        when.textContent = new Date(run.created_at).toLocaleString() + " · " + formatElapsed(run.run_started_at || run.created_at, run.status === "completed" ? run.updated_at : null);
        const link = document.createElement("a");
        link.href = run.html_url;
        link.target = "_blank";
        link.rel = "noopener";
        link.className = "mini-btn";
        link.textContent = "View";
        sub.appendChild(when);
        sub.appendChild(link);

        card.appendChild(top);
        card.appendChild(sub);
        historyJobsList.appendChild(card);
      });
    }

    // Dynamic polling interval: fast when active, gentle when idle
    clearTimeout(pollTimer);
    pollTimer = setTimeout(refreshJobs, activeRuns.length > 0 ? 5000 : 25000);
  }

  // Delete flow
  function promptDelete(model) {
    if (!authUser) {
      openModal(tokenModal);
      toast("Connect your GitHub token first to delete models.", "error");
      return;
    }
    pendingDeleteModel = model;
    deleteError.classList.add("hidden");
    deleteFilename.textContent = model.filename;
    deleteSourceChk.checked = false;

    const sharedByOthers = model.thumbFile && allModels.some(function (m) {
      return m.id !== model.id && m.thumbFile === model.thumbFile;
    });

    if (model.thumbFile && !sharedByOthers) {
      deleteSourceName.textContent = "input/" + model.thumbFile;
      deleteSourceRow.classList.remove("hidden");
    } else {
      deleteSourceRow.classList.add("hidden");
    }
    openModal(deleteModal);
  }

  deleteSelectedBtn.addEventListener("click", function () {
    if (activeModel && !activeModel.isLocal) promptDelete(activeModel);
  });

  confirmDeleteBtn.addEventListener("click", async function () {
    if (!pendingDeleteModel) return;
    deleteError.classList.add("hidden");
    confirmDeleteBtn.disabled = true;
    confirmDeleteBtn.textContent = "Deleting…";

    try {
      const m = pendingDeleteModel;
      await API.deleteFile(m.path, "Delete 3D model " + m.filename + " via HF_3d Studio");
      if (deleteSourceChk.checked && m.thumbFile) {
        await API.deleteFile("input/" + m.thumbFile, "Delete source image input/" + m.thumbFile + " via HF_3d Studio");
      }
      closeModal(deleteModal);
      toast("Deleted " + m.filename, "success");
      pendingDeleteModel = null;
      await refreshLibrary();
    } catch (err) {
      deleteError.textContent = "Delete failed: " + err.message;
      deleteError.classList.remove("hidden");
    } finally {
      confirmDeleteBtn.disabled = false;
      confirmDeleteBtn.textContent = "Delete Model";
    }
  });

  // Upload flow
  function updateGenerateBtnState() {
    const ok = Boolean(authUser && selectedUploadFile && sanitizeStem(modelNameInput.value));
    startGenerateBtn.disabled = !ok;
  }

  function setSelectedUploadFile(file) {
    uploadError.classList.add("hidden");
    if (!file) return;
    if (!/^image\/(png|jpeg|webp)$/i.test(file.type) && !/\.(png|jpe?g|webp)$/i.test(file.name)) {
      uploadError.textContent = "Please choose a PNG, JPG, or WebP image.";
      uploadError.classList.remove("hidden");
      return;
    }
    selectedUploadFile = file;
    if (uploadPreviewUrl) URL.revokeObjectURL(uploadPreviewUrl);
    uploadPreviewUrl = URL.createObjectURL(file);
    uploadPreviewImg.src = uploadPreviewUrl;
    uploadPreviewImg.classList.remove("hidden");
    uploadDropPrompt.classList.add("hidden");

    const stem = sanitizeStem(file.name) || "model";
    if (!modelNameInput.value.trim()) modelNameInput.value = stem;

    uploadFileMeta.textContent = file.name + " · " + formatBytes(file.size);
    uploadFileMeta.classList.remove("hidden");
    updateGenerateBtnState();
  }

  function openUploadModal() {
    uploadError.classList.add("hidden");
    uploadProgressWrap.classList.add("hidden");
    uploadProgressBar.style.width = "0%";
    uploadProgressPct.textContent = "0%";
    uploadAuthWarning.classList.toggle("hidden", Boolean(authUser));
    updateGenerateBtnState();
    openModal(uploadModal);
  }

  [openUploadBtn, emptyUploadBtn, inputsUploadBtn].forEach(function (b) {
    b.addEventListener("click", openUploadModal);
  });

  uploadConnectBtn.addEventListener("click", function () {
    closeModal(uploadModal);
    openModal(tokenModal);
  });

  imageFileInput.addEventListener("change", function () {
    if (imageFileInput.files && imageFileInput.files[0]) setSelectedUploadFile(imageFileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach(function (evtName) {
    imageDropZone.addEventListener(evtName, function (ev) {
      ev.preventDefault();
      imageDropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach(function (evtName) {
    imageDropZone.addEventListener(evtName, function (ev) {
      ev.preventDefault();
      imageDropZone.classList.remove("dragover");
    });
  });
  imageDropZone.addEventListener("drop", function (ev) {
    const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (f) setSelectedUploadFile(f);
  });

  modelNameInput.addEventListener("input", updateGenerateBtnState);

  document.querySelectorAll('input[name="engineChoice"]').forEach(function (radio) {
    radio.addEventListener("change", function () {
      document.querySelectorAll(".engine-card").forEach(function (card) {
        card.classList.toggle("active", card.contains(radio) && radio.checked);
      });
      sf3dOptionsRow.classList.toggle("hidden", radio.value === "triposr");
    });
  });

  startGenerateBtn.addEventListener("click", async function () {
    if (!authUser || !selectedUploadFile) return;
    const stem = sanitizeStem(modelNameInput.value);
    if (!stem) {
      uploadError.textContent = "Enter a valid model name (letters, numbers, underscore, or hyphen).";
      uploadError.classList.remove("hidden");
      return;
    }

    const extMatch = selectedUploadFile.name.match(/\.(png|jpe?g|webp)$/i);
    const ext = extMatch ? extMatch[0].toLowerCase().replace("jpeg", "jpg") : ".png";
    const remotePath = "input/" + stem + ext;
    const engineChoice = document.querySelector('input[name="engineChoice"]:checked').value;

    uploadError.classList.add("hidden");
    uploadProgressWrap.classList.remove("hidden");
    uploadProgressLabel.textContent = "Uploading " + remotePath + "…";
    uploadProgressPct.textContent = "0%";
    uploadProgressBar.style.width = "0%";
    startGenerateBtn.disabled = true;

    try {
      const buf = new Uint8Array(await selectedUploadFile.arrayBuffer());
      const commitMsg =
        engineChoice === "sf3d"
          ? "Upload " + remotePath + " via HF_3d Studio [skip-triposr]"
          : "Upload " + remotePath + " via HF_3d Studio";
      await API.uploadFileWithProgress(
        remotePath,
        buf,
        commitMsg,
        function (pct) {
          uploadProgressPct.textContent = pct + "%";
          uploadProgressBar.style.width = pct + "%";
        }
      );

      if (engineChoice === "both" || engineChoice === "sf3d") {
        uploadProgressLabel.textContent =
          engineChoice === "sf3d" ? "Starting dedicated SF3D job…" : "Starting SF3D alongside TripoSR…";
        await API.dispatchWorkflow("local-cpu-sf3d.yml", {
          texture_resolution: sf3dTexRes.value || "512",
          remesh_option: sf3dRemesh.value || "none",
          color_saturation: (sf3dColorBoost && sf3dColorBoost.value) || "1.45",
          remove_bg: !removeBgChk || removeBgChk.checked ? "true" : "false",
          force_rebuild: "false",
          cache_only: "false",
        });
      }

      toast(
        engineChoice === "sf3d"
          ? "Uploaded! Dedicated SF3D started (TripoSR skipped)."
          : engineChoice === "both"
          ? "Uploaded! TripoSR + SF3D started."
          : "Uploaded! TripoSR started automatically.",
        "success"
      );

      // Reset modal state
      selectedUploadFile = null;
      modelNameInput.value = "";
      imageFileInput.value = "";
      uploadPreviewImg.classList.add("hidden");
      uploadDropPrompt.classList.remove("hidden");
      uploadFileMeta.classList.add("hidden");
      closeModal(uploadModal);

      // Refresh inputs and immediately start fast polling for live % bar
      refreshLibrary();
      setTimeout(refreshJobs, 2500);
    } catch (err) {
      uploadError.textContent = err.message;
      uploadError.classList.remove("hidden");
    } finally {
      updateGenerateBtnState();
    }
  });

  // Token modal
  connectTokenBtn.addEventListener("click", function () {
    tokenError.classList.add("hidden");
    tokenInput.value = "";
    openModal(tokenModal);
  });

  saveTokenBtn.addEventListener("click", async function () {
    const raw = tokenInput.value.trim();
    tokenError.classList.add("hidden");
    if (!raw) {
      tokenError.textContent = "Paste your GitHub Personal Access Token first.";
      tokenError.classList.remove("hidden");
      return;
    }
    saveTokenBtn.disabled = true;
    saveTokenBtn.textContent = "Checking…";
    try {
      const info = await API.verifyToken(raw);
      API.saveToken(raw, rememberTokenChk.checked);
      authUser = info;
      tokenInput.value = "";
      updateAuthUI();
      closeModal(tokenModal);
      toast("Connected as @" + info.login, "success");
      refreshJobs();
    } catch (err) {
      tokenError.textContent = err.message;
      tokenError.classList.remove("hidden");
    } finally {
      saveTokenBtn.disabled = false;
      saveTokenBtn.textContent = "Verify & Save";
    }
  });

  disconnectTokenBtn.addEventListener("click", function () {
    API.clearToken();
    authUser = null;
    updateAuthUI();
    toast("GitHub token cleared from this browser.");
  });

  // model-viewer real download/load % progress
  viewer.addEventListener("progress", function (ev) {
    const frac = (ev.detail && typeof ev.detail.totalProgress === "number") ? ev.detail.totalProgress : 0;
    const pct = Math.max(0, Math.min(100, Math.round(frac * 100)));
    loadingText.textContent = pct < 100 ? "Downloading 3D mesh…" : "Finalizing…";
    loadingPct.textContent = pct + "%";
    loadingBar.style.width = pct + "%";
  });

  viewer.addEventListener("load", function () {
    loadingBar.style.width = "100%";
    loadingPct.textContent = "100%";
    setTimeout(function () { loadingOverlay.classList.add("hidden"); }, 180);
    clearError();
  });

  viewer.addEventListener("error", function () {
    if (activeModel && activeModel.fallbackUrl && !triedFallback) {
      triedFallback = true;
      viewer.src = activeModel.fallbackUrl;
      downloadBtn.href = activeModel.fallbackUrl;
      return;
    }
    loadingOverlay.classList.add("hidden");
    showError("Could not load this 3D model. Try downloading it directly or checking GitHub.");
  });

  // Controls
  toggleRotateBtn.addEventListener("click", function () {
    const on = viewer.hasAttribute("auto-rotate");
    if (on) { viewer.removeAttribute("auto-rotate"); toggleRotateBtn.classList.remove("active"); }
    else { viewer.setAttribute("auto-rotate", ""); toggleRotateBtn.classList.add("active"); }
  });

  resetViewBtn.addEventListener("click", function () {
    if (typeof viewer.resetTurntableRotation === "function") viewer.resetTurntableRotation();
    viewer.cameraOrbit = "auto auto auto";
    viewer.fieldOfView = "auto";
    if (typeof viewer.jumpCameraToGoal === "function") viewer.jumpCameraToGoal();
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
      document.querySelectorAll(".swatch").forEach(function (s) { s.classList.toggle("active", s === btn); });
    });
  });

  searchInput.addEventListener("input", renderModelsList);

  filterPills.querySelectorAll(".filter-pill").forEach(function (pill) {
    pill.addEventListener("click", function () {
      activeFilter = pill.dataset.filter;
      filterPills.querySelectorAll(".filter-pill").forEach(function (p) { p.classList.toggle("active", p === pill); });
      renderModelsList();
    });
  });

  refreshBtn.addEventListener("click", function () { refreshLibrary(); });
  refreshJobsBtn.addEventListener("click", function () { refreshJobs(); });

  localFileInput.addEventListener("change", function () {
    if (localFileInput.files && localFileInput.files[0]) {
      loadLocalFile(localFileInput.files[0]);
      localFileInput.value = "";
    }
  });

  // Drag & drop local .glb onto stage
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
    } else if (file && /\.(png|jpe?g|webp)$/i.test(file.name)) {
      setSelectedUploadFile(file);
      openUploadModal();
    } else if (file) {
      showError("Drop a .glb/.gltf to preview, or a .png/.jpg/.webp to create a new 3D model.");
    }
  });

  async function init() {
    await hydrateAuth();
    await refreshLibrary();
    refreshJobs();
  }

  init();
})();
