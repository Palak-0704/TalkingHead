import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const views = ["home", "colab", "studio"];
const outputStates = ["state-idle", "state-progress", "state-result", "state-failed"];
const showView = (name) => {
  views.forEach((v) => { const el = $(v); if (el) el.hidden = v !== name; });
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === name);
  });
  if (name === "colab") refreshColabTab();
};
const showOutput = (name) => outputStates.forEach((s) => { const el = $(s); if (el) el.hidden = s !== name; });
const wait = (ms) => new Promise((done) => setTimeout(done, ms));

let avatarValid = true;
let flameValid = true;
let stopViewer = null;

function updateSendButton() {
  $("send").disabled = !$("file").files.length || !avatarValid || !flameValid;
}

function showModelPopup(title, message) {
  const dlg = $("model-dialog");
  if (!dlg) return alert(`${title}\n\n${message}`);
  $("modal-title").textContent = title;
  $("modal-msg").textContent = message;
  if (typeof dlg.showModal === "function") dlg.showModal();
  else dlg.setAttribute("open", "");
}

if ($("modal-ok")) {
  $("modal-ok").onclick = () => {
    const dlg = $("model-dialog");
    if (typeof dlg.close === "function") dlg.close();
    else dlg.removeAttribute("open");
  };
}

function saveRecent(id, label) {
  const list = JSON.parse(localStorage.getItem("ths_recent") || "[]").filter((x) => x.id !== id);
  list.unshift({ id, label });
  localStorage.setItem("ths_recent", JSON.stringify(list.slice(0, 6)));
  renderRecent();
}

async function deleteJob(id) {
  await request(`/api/jobs/${id}`, { method: "DELETE" });
  if (location.hash.slice(1) === id) {
    if (stopViewer) stopViewer();
    history.replaceState(null, "", location.pathname);
    $("video").removeAttribute("src");
    $("audio3d").removeAttribute("src");
    showOutput("state-idle");
  }
  await renderRecent();
}

async function renderRecent() {
  const tbody = $("recent-body");
  if (!tbody) return;
  try {
    const res = await request("/api/jobs");
    const jobs = res.jobs || [];
    tbody.innerHTML = "";
    if (!jobs.length) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="5" class="muted">No outputs yet.</td>`;
      tbody.appendChild(tr);
      return;
    }
    for (const j of jobs) {
      const tr = document.createElement("tr");
      const type = j.rigged ? "Rigged .glb" : j.has_flame ? "Custom .pt" : "FLAME mesh";
      const tdId = document.createElement("td");
      tdId.innerHTML = `<code>${j.id.slice(0, 8)}</code>`;
      const tdType = document.createElement("td");
      tdType.textContent = type;
      const tdStyle = document.createElement("td");
      tdStyle.textContent = j.style || "natural_0";
      const tdStatus = document.createElement("td");
      tdStatus.innerHTML = `<span class="status-pill ${j.status}">${j.status}</span>`;

      const tdAct = document.createElement("td");
      tdAct.className = "table-actions";
      if (j.status === "done") {
        const openBtn = document.createElement("button");
        openBtn.type = "button";
        openBtn.className = "btn-secondary btn-sm";
        openBtn.textContent = "Open";
        openBtn.onclick = () => { location.hash = j.id; follow(j.id).catch(fail); };
        tdAct.appendChild(openBtn);
        if (j.has_video) {
          const dl = document.createElement("a");
          dl.className = "btn-secondary btn-sm";
          dl.href = `/api/jobs/${j.id}/video.mp4`;
          dl.download = `talking-head-${j.id.slice(0, 8)}.mp4`;
          dl.textContent = "MP4";
          tdAct.appendChild(dl);
        }
      }
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-danger btn-sm";
      delBtn.textContent = "Delete";
      delBtn.disabled = j.status === "running";
      delBtn.onclick = () => deleteJob(j.id).catch(fail);
      tdAct.appendChild(delBtn);

      tr.append(tdId, tdType, tdStyle, tdStatus, tdAct);
      tbody.appendChild(tr);
    }
  } catch {
    tbody.innerHTML = `<tr><td colspan="5" class="muted">Could not load outputs.</td></tr>`;
  }
}

if ($("refresh-jobs")) $("refresh-jobs").onclick = () => renderRecent();

function updateChecklist(stageText) {
  const s = (stageText || "").toLowerCase();
  let step = 1; // 0: upload, 1: gpu, 2: motion, 3: render
  if (s.includes("render") || s.includes("mapping")) step = 3;
  else if (s.includes("motion") || s.includes("loading the model") || s.includes("generating")) step = 2;
  else if (s.includes("colab") || s.includes("gpu") || s.includes("worker") || s.includes("package") || s.includes("weight") || s.includes("ready")) step = 1;

  const items = Array.from($("checklist").querySelectorAll("li"));
  items.forEach((li, idx) => {
    li.className = idx < step ? "done" : idx === step ? "active" : "";
  });
}

async function request(url, options = {}) {
  const token = sessionStorage.getItem("ths_admin_token");
  if (token) {
    options.headers = { ...(options.headers || {}), "X-Admin-Token": token };
  }
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (response.status === 401 && url.startsWith("/api/colab/")) {
    const entered = window.prompt("Enter ADMIN_TOKEN to manage Colab:");
    if (entered) {
      sessionStorage.setItem("ths_admin_token", entered.trim());
      return request(url, options);
    }
  }
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : `Server error ${response.status}`);
  }
  return body;
}

async function showRiggedResult(id) {
  if (stopViewer) stopViewer();
  $("video").hidden = true;
  $("download").hidden = true;
  $("viewer3d").hidden = false;

  const motion = await request(`/api/jobs/${id}/motion.json`);
  const canvas = $("canvas3d");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setSize(512, 512, false);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x14181e);
  const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
  const controls = new OrbitControls(camera, canvas);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.5));
  const dir = new THREE.DirectionalLight(0xffffff, 1.2);
  dir.position.set(1, 2, 3);
  scene.add(dir);

  const gltf = await new GLTFLoader().loadAsync(`/api/jobs/${id}/avatar.glb`);
  scene.add(gltf.scene);

  const morphMeshes = [];
  let jawBone = null;
  let headBone = null;
  gltf.scene.traverse((obj) => {
    if (obj.isMesh && obj.morphTargetDictionary && obj.morphTargetInfluences) {
      morphMeshes.push(obj);
    }
    if (obj.isBone && motion.jaw_bone && obj.name === motion.jaw_bone) jawBone = obj;
    if (obj.isBone && motion.head_bone && obj.name === motion.head_bone) headBone = obj;
  });

  gltf.scene.updateMatrixWorld(true);
  if (headBone) {
    const headPos = new THREE.Vector3();
    headBone.getWorldPosition(headPos);
    camera.position.set(headPos.x, headPos.y + 0.03, headPos.z + 0.55);
    controls.target.set(headPos.x, headPos.y + 0.02, headPos.z);
  } else {
    const box = new THREE.Box3().setFromObject(gltf.scene);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length() || 1;
    camera.position.set(center.x, center.y + size * 0.08, center.z + size * 1.1);
    controls.target.copy(center);
  }
  controls.update();

  const pickTarget = (dict, names) => names.find((n) => dict[n] !== undefined);
  const meshBindings = morphMeshes.map((mesh) => ({
    mesh,
    openKey: pickTarget(mesh.morphTargetDictionary, ["jawOpen", "mouthOpen", "viseme_aa"]),
    funnelKey: pickTarget(mesh.morphTargetDictionary, ["mouthFunnel", "viseme_O"]),
    smileLeftKey: pickTarget(mesh.morphTargetDictionary, ["mouthSmileLeft", "mouthSmile"]),
    smileRightKey: pickTarget(mesh.morphTargetDictionary, ["mouthSmileRight"]),
  }));

  const baseJawX = jawBone ? jawBone.rotation.x : 0;
  const baseHead = headBone ? headBone.rotation.clone() : null;

  const audio = $("audio3d");
  audio.src = `/api/jobs/${id}/audio`;
  let alive = true;
  stopViewer = () => { alive = false; renderer.dispose(); };

  function animate() {
    if (!alive) return;
    requestAnimationFrame(animate);
    const maxF = Math.max(0, motion.frames - 1);
    const exact = Math.min(Math.max(0, audio.currentTime * motion.fps), maxF);
    const f0 = Math.floor(exact);
    const f1 = Math.min(f0 + 1, maxF);
    const alpha = exact - f0;
    const sample = (arr) => (arr ? (arr[f0] ?? 0) * (1 - alpha) + (arr[f1] ?? 0) * alpha : 0);

    if (motion.mode === "blendshapes" && motion.blendshapes) {
      for (const b of meshBindings) {
        const dict = b.mesh.morphTargetDictionary;
        const inf = b.mesh.morphTargetInfluences;
        if (b.openKey) inf[dict[b.openKey]] = sample(motion.blendshapes[b.openKey]) * 0.9;
        if (b.funnelKey) inf[dict[b.funnelKey]] = sample(motion.blendshapes[b.funnelKey]) * 0.6;
        if (b.smileLeftKey) inf[dict[b.smileLeftKey]] = sample(motion.blendshapes[b.smileLeftKey]);
        if (b.smileRightKey) inf[dict[b.smileRightKey]] = sample(motion.blendshapes[b.smileRightKey]);
      }
    } else if (jawBone && motion.blendshapes?.jawOpen) {
      jawBone.rotation.x = baseJawX + sample(motion.blendshapes.jawOpen) * 0.35;
    }
    if (headBone && baseHead && motion.headRotation?.[f0]) {
      const r0 = motion.headRotation[f0];
      const r1 = motion.headRotation[f1] || r0;
      const pitch = r0[0] * (1 - alpha) + r1[0] * alpha;
      const yaw = r0[1] * (1 - alpha) + r1[1] * alpha;
      const roll = r0[2] * (1 - alpha) + r1[2] * alpha;
      headBone.rotation.set(baseHead.x + pitch * 0.5, baseHead.y + yaw * 0.5, baseHead.z + roll * 0.5);
    }
    controls.update();
    renderer.render(scene, camera);
  }
  animate();
  showOutput("state-result");
}

async function follow(id) {
  showView("studio");
  showOutput("state-progress");
  const started = Date.now();
  let misses = 0;
  let lastJob = null;
  for (;;) {
    let job;
    try {
      job = await request(`/api/jobs/${id}`);
      lastJob = job;
      misses = 0;
    } catch (error) {
      if (++misses >= 5) throw error;
    }
    if (job?.status === "done") break;
    if (job?.status === "failed") throw new Error(job.error);
    if ($("cancel")) $("cancel").hidden = job?.status !== "queued";
    if (job) {
      $("stage").textContent = job.stage || "Waiting in the queue";
      updateChecklist(job.stage);
    }
    try {
      const logRes = await request("/api/colab/logs");
      if (logRes.logs && logRes.logs.length && $("studio-logs")) {
        $("studio-logs").hidden = false;
        $("studio-logs").textContent = logRes.logs.join("\n");
        $("studio-logs").scrollTop = $("studio-logs").scrollHeight;
      }
    } catch {}
    const seconds = Math.round((Date.now() - started) / 1000);
    $("time").textContent = `${seconds} s elapsed. First run can take a few minutes.`;
    await wait(2000);
  }
  if (lastJob?.rigged) {
    await showRiggedResult(id);
  } else {
    if (stopViewer) stopViewer();
    $("viewer3d").hidden = true;
    $("video").hidden = false;
    $("download").hidden = false;
    $("video").src = $("download").href = `/api/jobs/${id}/video.mp4`;
    showOutput("state-result");
  }
  renderRecent();
}

function fail(error) {
  $("error").textContent = error.message;
  showOutput("state-failed");
}

$("start").onclick = () => showView("colab");
$("go-studio").onclick = () => showView("studio");
$("nav-home").onclick = (e) => { e.preventDefault(); showView("home"); };
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.onclick = () => showView(btn.dataset.tab);
});

let pendingState = "";

async function refreshColabTab() {
  const [specsRes, statusRes] = await Promise.allSettled([
    request("/api/colab/specs"),
    request("/api/colab/status"),
  ]);

  if (specsRes.status === "fulfilled") {
    const specs = specsRes.value;
    const sel = $("cb-gpu");
    sel.innerHTML = "";
    for (const s of specs.specs || []) {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.label;
      if (s.id === specs.current) opt.selected = true;
      sel.appendChild(opt);
    }
    sel.onchange = () => request("/api/colab/gpu", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ gpu: sel.value }),
    });
  }

  const authEl = $("cb-auth");
  const oauthBox = $("cb-oauth-box");
  const sessEl = $("cb-sess");

  if (statusRes.status !== "fulfilled") {
    $("engine-label").textContent = "Engine: offline";
    authEl.innerHTML = `<p class="hint bad">Could not reach backend.</p>`;
    sessEl.innerHTML = `<p class="muted">Unavailable while offline.</p>`;
    return;
  }

  const info = statusRes.value;
  $("engine-label").textContent = `Engine: ${info.engine}`;
  if ($("side-stop-colab")) $("side-stop-colab").hidden = info.engine !== "colab";
  const badge = $("colab-badge");
  badge.textContent = info.ready ? "Ready" : "Setup";
  badge.className = `badge ${info.ready ? "ok" : ""}`;

  if (!info.configured) {
    authEl.innerHTML = `<p class="hint bad">${info.setup || "Colab CLI not found."}</p>`;
    oauthBox.hidden = true;
    sessEl.innerHTML = `<p class="muted">Colab CLI not configured.</p>`;
    return;
  }

  if (info.authenticated) {
    oauthBox.hidden = true;
    authEl.innerHTML = `
      <div class="colab-actions">
        <span class="hint ok grow-input">Signed in as ${info.email || "Google Account"}</span>
        <button id="cb-out" class="btn-secondary">Sign out</button>
      </div>`;
    $("cb-out").onclick = async () => {
      await request("/api/colab/logout", { method: "POST" });
      refreshColabTab();
    };
    sessEl.innerHTML = `<p class="muted">Checking active Colab sessions...</p>`;
    try {
      const sr = await request("/api/colab/sessions");
      if (sr.sessions && sr.sessions.length) {
        sessEl.innerHTML = `
          <div class="colab-actions">
            <span class="muted grow-input">Active Colab sessions (${sr.sessions.length})</span>
            <button id="cb-stop-all" class="btn-secondary">Stop session</button>
          </div>
          <pre class="console-box">${sr.sessions.join("\n")}</pre>`;
        $("cb-stop-all").onclick = async () => {
          await request("/api/colab/stop-all", { method: "POST" });
          refreshColabTab();
        };
      } else {
        sessEl.innerHTML = `<p class="muted">No active Colab sessions. Click Start Colab &amp; Load Model below.</p>`;
      }
    } catch {
      sessEl.innerHTML = `<p class="muted">Could not fetch Colab sessions.</p>`;
    }
  } else {
    authEl.innerHTML = `
      <div class="colab-actions">
        <span class="muted grow-input">${info.problem || "Sign in to provision GPUs via Colab CLI"}</span>
        <button id="cb-in" class="btn-primary">Sign in with Google</button>
      </div>`;
    sessEl.innerHTML = `<p class="muted">Sign in first to view Colab sessions.</p>`;
    $("cb-in").onclick = async () => {
      const res = await request("/api/colab/login", { method: "POST" });
      pendingState = res.state_id;
      $("cb-oauth-link").href = res.authorization_url;
      window.open(res.authorization_url, "_blank", "noopener,noreferrer");
      oauthBox.hidden = false;
    };
  }
}

$("cb-finish").onclick = async () => {
  const code = $("cb-code").value.trim();
  const msg = $("colab-status-msg");
  msg.hidden = false;
  try {
    await request("/api/colab/callback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ state_id: pendingState, code }),
    });
    $("cb-code").value = "";
    msg.className = "hint ok";
    msg.textContent = "Signed in to Google Colab!";
    await refreshColabTab();
  } catch (err) {
    msg.className = "hint bad";
    msg.textContent = err.message;
  }
};

$("colab-btn").onclick = async () => {
  const btn = $("colab-btn");
  const msg = $("colab-status-msg");
  const logsEl = $("colab-logs");
  msg.hidden = false;
  const info = await request("/api/colab/status");
  if (!info.ready) {
    msg.className = "hint bad";
    msg.textContent = !info.authenticated
      ? "Please sign in with Google first."
      : "Set FLAME_LICENSE_ACCEPTED=1 after accepting the FLAME license.";
    return;
  }

  btn.disabled = true;
  btn.textContent = "Starting Colab & Loading Model...";
  msg.className = "hint";
  msg.textContent = "Starting Colab GPU session and loading ARTalk...";
  logsEl.hidden = false;
  logsEl.textContent = "Starting...";

  try {
    await request("/api/colab/prepare", { method: "POST" });
    for (;;) {
      const res = await request("/api/colab/logs");
      if (res.logs && res.logs.length) {
        logsEl.textContent = res.logs.join("\n");
        logsEl.scrollTop = logsEl.scrollHeight;
      }
      if (res.state === "ready") {
        msg.className = "hint ok";
        msg.textContent = "Colab GPU and ARTalk ready! Moving to Upload & Studio...";
        await refreshColabTab();
        await wait(1200);
        showView("studio");
        break;
      }
      if (res.state === "failed") {
        throw new Error(res.error || "Colab setup failed.");
      }
      await wait(1500);
    }
  } catch (err) {
    msg.className = "hint bad";
    msg.textContent = err.message;
  } finally {
    btn.disabled = false;
    btn.textContent = "Start Colab & Load Model";
  }
};

async function stopColabSession(triggerBtn) {
  const msg = $("colab-status-msg");
  const logsEl = $("colab-logs");
  if (triggerBtn) triggerBtn.disabled = true;
  if (msg) {
    msg.hidden = false;
    msg.className = "hint";
    msg.textContent = "Stopping Colab session...";
  }
  try {
    const res = await request("/api/colab/stop-all", { method: "POST" });
    if (logsEl) {
      logsEl.hidden = false;
      logsEl.textContent = res.output || "Colab session stopped.";
    }
    if (msg) {
      msg.className = "hint ok";
      msg.textContent = "Colab session stopped.";
    }
    await refreshColabTab();
  } catch (err) {
    if (msg) {
      msg.className = "hint bad";
      msg.textContent = err.message;
    }
  } finally {
    if (triggerBtn) triggerBtn.disabled = false;
  }
}

if ($("colab-stop-btn")) $("colab-stop-btn").onclick = () => stopColabSession($("colab-stop-btn"));
if ($("side-stop-colab")) $("side-stop-colab").onclick = () => stopColabSession($("side-stop-colab"));

const drop = $("audio-drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("dragover"); };
drop.ondragleave = () => drop.classList.remove("dragover");
drop.ondrop = (e) => {
  e.preventDefault();
  drop.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    $("file").files = e.dataTransfer.files;
    $("file").onchange();
  }
};

$("file").onchange = () => {
  const f = $("file").files[0];
  $("audio-label").textContent = f ? f.name : "Choose audio file or drop it here";
  updateSendButton();
};

$("flame").onchange = async () => {
  const status = $("flame-status");
  const file = $("flame").files[0];
  if (!file) {
    flameValid = true;
    if (status) status.hidden = true;
    updateSendButton();
    return;
  }
  if (status) {
    status.hidden = false;
    status.className = "hint";
    status.textContent = "Checking .pt model...";
  }
  const data = new FormData();
  data.append("flame_model", file);
  try {
    const info = await request("/api/models/inspect-pt", { method: "POST", body: data });
    flameValid = Boolean(info.eligible);
    if (status) {
      status.className = `hint ${flameValid ? "ok" : "bad"}`;
      status.textContent = info.reason;
    }
    if (!flameValid) {
      showModelPopup("Incompatible .pt model", `${info.reason} Please choose a different model.`);
      $("flame").value = "";
      flameValid = true;
    }
  } catch (error) {
    flameValid = false;
    if (status) {
      status.className = "hint bad";
      status.textContent = error.message;
    }
    showModelPopup("Incompatible .pt model", `${error.message} Please choose a different model.`);
    $("flame").value = "";
    flameValid = true;
  }
  updateSendButton();
};

$("avatar").onchange = async () => {
  const status = $("avatar-status");
  const file = $("avatar").files[0];
  if (!file) {
    avatarValid = true;
    status.hidden = true;
    updateSendButton();
    return;
  }
  status.hidden = false;
  status.className = "hint";
  status.textContent = "Checking GLB rig...";
  const data = new FormData();
  data.append("avatar", file);
  try {
    const info = await request("/api/avatars/inspect", { method: "POST", body: data });
    avatarValid = Boolean(info.eligible);
    status.className = `hint ${avatarValid ? "ok" : "bad"}`;
    status.textContent = info.reason;
    if (!avatarValid) {
      showModelPopup("Incompatible .glb avatar", `${info.reason} Please choose a different model.`);
      $("avatar").value = "";
      avatarValid = true;
    }
  } catch (error) {
    avatarValid = false;
    status.className = "hint bad";
    status.textContent = error.message;
    showModelPopup("Incompatible .glb avatar", `${error.message} Please choose a different model.`);
    $("avatar").value = "";
    avatarValid = true;
  }
  updateSendButton();
};

$("cancel").onclick = async () => {
  const id = location.hash.slice(1);
  if (id) await request(`/api/jobs/${id}`, { method: "DELETE" }).catch(fail);
};

$("send").onclick = async () => {
  const audioFile = $("file").files[0];
  const data = new FormData();
  data.append("audio", audioFile);
  data.append("style", $("style").value);
  if ($("flame").files[0]) data.append("flame_model", $("flame").files[0]);
  if ($("avatar").files[0]) data.append("avatar", $("avatar").files[0]);
  $("stage").textContent = "Uploading";
  $("time").textContent = "";
  updateChecklist("upload");
  showOutput("state-progress");
  try {
    const { id } = await request("/api/jobs", { method: "POST", body: data });
    location.hash = id;
    renderRecent();
    await follow(id);
  } catch (error) {
    fail(error);
  }
};

if ($("delete-result")) {
  $("delete-result").onclick = () => {
    const id = location.hash.slice(1);
    if (id) deleteJob(id).catch(fail);
  };
}

document.querySelectorAll(".again").forEach((button) => {
  button.onclick = () => {
    if (stopViewer) stopViewer();
    history.replaceState(null, "", location.pathname);
    $("file").value = "";
    $("flame").value = "";
    $("avatar").value = "";
    $("audio-label").textContent = "Choose audio file or drop it here";
    if ($("flame-status")) $("flame-status").hidden = true;
    $("avatar-status").hidden = true;
    avatarValid = true;
    flameValid = true;
    $("video").removeAttribute("src");
    $("audio3d").removeAttribute("src");
    updateSendButton();
    showOutput("state-idle");
  };
});

renderRecent();
refreshColabTab();
if (location.hash) follow(location.hash.slice(1)).catch(fail);
else showView("home");
