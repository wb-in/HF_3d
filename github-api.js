(function (global) {
  "use strict";

  const OWNER = "wb-in";
  const NAME = "HF_3d";
  const BRANCH = "main";
  const API = "https://api.github.com/repos/" + OWNER + "/" + NAME;
  const RAW = "https://raw.githubusercontent.com/" + OWNER + "/" + NAME + "/" + BRANCH + "/";

  const TOKEN_KEY_LOCAL = "hf3d_gh_pat_local";
  const TOKEN_KEY_SESSION = "hf3d_gh_pat_session";

  function getToken() {
    return (sessionStorage.getItem(TOKEN_KEY_SESSION) || localStorage.getItem(TOKEN_KEY_LOCAL) || "").trim();
  }

  function saveToken(token, persistLocal) {
    clearToken();
    const clean = (token || "").trim();
    if (!clean) return;
    if (persistLocal) {
      localStorage.setItem(TOKEN_KEY_LOCAL, clean);
    } else {
      sessionStorage.setItem(TOKEN_KEY_SESSION, clean);
    }
  }

  function clearToken() {
    localStorage.removeItem(TOKEN_KEY_LOCAL);
    sessionStorage.removeItem(TOKEN_KEY_SESSION);
  }

  function buildHeaders(useAuth, hasJson) {
    const h = { Accept: "application/vnd.github+json" };
    if (hasJson) h["Content-Type"] = "application/json";
    if (useAuth) {
      const tok = getToken();
      if (tok) h.Authorization = "Bearer " + tok;
    }
    return h;
  }

  async function apiJson(url, opts) {
    const options = opts || {};
    const useAuth = options.auth !== false;
    const hasBody = options.body !== undefined;
    const resp = await fetch(url, {
      method: options.method || "GET",
      headers: buildHeaders(useAuth, hasBody),
      body: hasBody ? JSON.stringify(options.body) : undefined,
      cache: "no-store",
    });
    const text = await resp.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch (_e) { data = null; }
    if (!resp.ok) {
      const msg = (data && data.message) ? data.message : ("HTTP " + resp.status);
      const err = new Error(msg);
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  function bytesToBase64(bytes) {
    const chunkSize = 0x8000;
    let binary = "";
    for (let i = 0; i < bytes.length; i += chunkSize) {
      const slice = bytes.subarray(i, i + chunkSize);
      binary += String.fromCharCode.apply(null, slice);
    }
    return btoa(binary);
  }

  async function verifyToken(tokenOverride) {
    const tok = (tokenOverride !== undefined ? tokenOverride : getToken()).trim();
    if (!tok) throw new Error("Token is empty.");
    const headers = { Accept: "application/vnd.github+json", Authorization: "Bearer " + tok };
    const [userResp, repoResp] = await Promise.all([
      fetch("https://api.github.com/user", { headers, cache: "no-store" }),
      fetch(API, { headers, cache: "no-store" }),
    ]);
    if (!userResp.ok) throw new Error("Invalid GitHub token (HTTP " + userResp.status + ").");
    if (!repoResp.ok) throw new Error("Token cannot access " + OWNER + "/" + NAME + " (HTTP " + repoResp.status + ").");
    const user = await userResp.json();
    const repo = await repoResp.json();
    return {
      login: user.login,
      avatarUrl: user.avatar_url,
      canPush: Boolean(repo.permissions && repo.permissions.push),
    };
  }

  async function listFolder(folder) {
    return apiJson(API + "/contents/" + folder + "?ref=" + BRANCH + "&t=" + Date.now(), { auth: Boolean(getToken()) });
  }

  async function getFileSha(path) {
    try {
      const info = await apiJson(API + "/contents/" + path + "?ref=" + BRANCH + "&t=" + Date.now(), { auth: Boolean(getToken()) });
      return info && info.sha ? info.sha : null;
    } catch (err) {
      if (err.status === 404) return null;
      throw err;
    }
  }

  function uploadFileWithProgress(path, fileBytes, message, onProgress) {
    return new Promise(async function (resolve, reject) {
      const tok = getToken();
      if (!tok) {
        reject(new Error("Connect your GitHub token first to upload images."));
        return;
      }
      let existingSha = null;
      try {
        existingSha = await getFileSha(path);
      } catch (err) {
        reject(err);
        return;
      }
      const payload = JSON.stringify({
        message: message,
        content: bytesToBase64(fileBytes),
        branch: BRANCH,
        ...(existingSha ? { sha: existingSha } : {}),
      });

      const xhr = new XMLHttpRequest();
      xhr.open("PUT", API + "/contents/" + path, true);
      xhr.setRequestHeader("Accept", "application/vnd.github+json");
      xhr.setRequestHeader("Authorization", "Bearer " + tok);
      xhr.setRequestHeader("Content-Type", "application/json");

      xhr.upload.onprogress = function (ev) {
        if (ev.lengthComputable && typeof onProgress === "function") {
          onProgress(Math.round((ev.loaded / ev.total) * 100));
        }
      };

      xhr.onload = function () {
        let data = null;
        try { data = JSON.parse(xhr.responseText || "{}"); } catch (_e) {}
        if (xhr.status >= 200 && xhr.status < 300) {
          if (typeof onProgress === "function") onProgress(100);
          resolve(data);
        } else {
          const msg = (data && data.message) ? data.message : ("Upload failed (HTTP " + xhr.status + ")");
          reject(new Error(msg));
        }
      };

      xhr.onerror = function () {
        reject(new Error("Network error while uploading image."));
      };

      xhr.send(payload);
    });
  }

  async function deleteFile(path, message) {
    const tok = getToken();
    if (!tok) throw new Error("Connect your GitHub token first to delete files.");
    const sha = await getFileSha(path);
    if (!sha) throw new Error("File not found in GitHub: " + path);
    return apiJson(API + "/contents/" + path, {
      method: "DELETE",
      auth: true,
      body: { message: message, sha: sha, branch: BRANCH },
    });
  }

  async function dispatchWorkflow(workflowFile, inputs) {
    const tok = getToken();
    if (!tok) throw new Error("Connect your GitHub token first to start a workflow.");
    return apiJson(API + "/actions/workflows/" + workflowFile + "/dispatches", {
      method: "POST",
      auth: true,
      body: { ref: BRANCH, inputs: inputs || {} },
    });
  }

  async function listRuns(perPage) {
    const data = await apiJson(API + "/actions/runs?per_page=" + (perPage || 8) + "&t=" + Date.now(), {
      auth: Boolean(getToken()),
    });
    return (data && Array.isArray(data.workflow_runs)) ? data.workflow_runs : [];
  }

  async function listJobs(runId) {
    const data = await apiJson(API + "/actions/runs/" + runId + "/jobs?t=" + Date.now(), {
      auth: Boolean(getToken()),
    });
    return (data && Array.isArray(data.jobs)) ? data.jobs : [];
  }

  async function cancelRun(runId) {
    const tok = getToken();
    if (!tok) throw new Error("Connect your GitHub token first to cancel a job.");
    return apiJson(API + "/actions/runs/" + runId + "/cancel", {
      method: "POST",
      auth: true,
    });
  }

  global.HF3D_API = {
    OWNER,
    NAME,
    BRANCH,
    RAW,
    getToken,
    saveToken,
    clearToken,
    verifyToken,
    listFolder,
    uploadFileWithProgress,
    deleteFile,
    dispatchWorkflow,
    listRuns,
    listJobs,
    cancelRun,
  };
})(window);
