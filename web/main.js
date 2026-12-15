const byId = (id) => document.getElementById(id);
const canvas = byId("canvas");
const canvasImage = byId("canvas-image");
const canvasVideo = byId("canvas-video");
const fileInput = byId("photo-file");
const roleSelect = byId("role");
const run = byId("run");
const exampleList = byId("example-list");
const videoList = byId("video-example-list");
const tabs = [...document.querySelectorAll("[data-view]")];
const labels = {
  original: "原图", result: "人物替换结果", direct: "直接覆盖结果",
  pose: "人物轮廓和关节", mask: "背景修补区域",
};

let source;
let result;
let roles = [];
let busy = false;

async function request(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) {
    const message = typeof body.detail === "string" ? body.detail : "请求内容有误，请重新选择。";
    throw new Error(message);
  }
  return body;
}

function setIssue(message = "") {
  const issue = byId("issue");
  issue.hidden = !message;
  issue.textContent = message;
}

function showView(view) {
  const video = source?.kind === "video";
  const url = view === "original" ? source?.preview : video ? result?.video : result?.images[view];
  for (const tab of tabs) {
    const selected = tab.dataset.view === view;
    tab.hidden = video && !["original", "result"].includes(tab.dataset.view);
    tab.setAttribute("aria-selected", selected);
    tab.tabIndex = selected ? 0 : -1;
    tab.disabled = tab.hidden || (tab.dataset.view !== "original" && !result);
    if (selected) canvas.setAttribute("aria-labelledby", tab.id);
  }
  canvasImage.hidden = video || !url;
  canvasVideo.hidden = !video || !url;
  byId("empty").hidden = Boolean(url);
  if (video && url) {
    canvasVideo.setAttribute("aria-label", view === "original" ? "原视频" : "替换视频");
    if (canvasVideo.getAttribute("src") !== url) canvasVideo.src = url;
    canvasImage.removeAttribute("src");
  } else {
    if (canvasVideo.hasAttribute("src")) {
      canvasVideo.pause();
      canvasVideo.removeAttribute("src");
      canvasVideo.load();
    }
    if (url) {
      canvasImage.alt = labels[view];
      canvasImage.src = url;
    } else {
      canvasImage.removeAttribute("src");
    }
  }
  const download = byId("download");
  download.hidden = view === "original" || !url;
  if (!download.hidden) {
    download.href = url;
    download.download = video ? "角色替换.mp4" : `角色迁移-${labels[view]}.png`;
  }
}

function syncControls() {
  run.disabled = busy || !source || !roleSelect.value;
  roleSelect.disabled = busy || !roles.length;
  byId("video-range").hidden = source?.kind !== "video";
  for (const id of ["upload", "refresh-roles", "pose-options", "repair-options", "video-range"]) {
    byId(id).disabled = busy;
  }
  for (const button of document.querySelectorAll("button[data-example]")) {
    button.disabled = busy;
  }
  byId("working").hidden = !busy;
  canvas.setAttribute("aria-busy", busy);
}

const fullVideo = document.querySelector('[name="range"][value="full"]');
byId("video-range").addEventListener("change", () => {
  byId("clip-fields").hidden = fullVideo.checked;
});

function selectSource(next) {
  if (busy) return;
  filterExamples(next.kind);
  const oldPreview = source?.file ? source.preview : null;
  source = next;
  result = null;
  for (const button of document.querySelectorAll("button[data-example]")) {
    button.setAttribute("aria-pressed", button.dataset.kind === next.kind && button.dataset.example === next.example);
  }
  fullVideo.checked = true;
  byId("clip-fields").hidden = true;
  byId("video-start").value = 0;
  byId("video-length").value = "";
  byId("status").textContent = next.name;
  byId("dimensions").textContent = "";
  setIssue();
  showView("original");
  if (oldPreview) URL.revokeObjectURL(oldPreview);
  syncControls();
  if (next.kind === "video" && matchMedia("(max-width: 700px)").matches) {
    byId("canvas").closest(".canvas-card").scrollIntoView({block: "start"});
  }
}

function upload(file) {
  if (!file || busy) return;
  const extension = file.name.toLowerCase().split(".").pop();
  const isVideo = ["mp4", "webm", "mov", "m4v"].includes(extension);
  const isPhoto = ["jpg", "jpeg", "png", "webp"].includes(extension);
  if (!isVideo && !isPhoto) {
    setIssue("请选择 JPG、PNG、WebP 照片或 MP4、WebM、MOV、M4V 视频。");
    return;
  }
  const max = isVideo ? 256 : 32;
  if (file.size > max * 1024 * 1024) {
    setIssue(`文件最大支持 ${max} MB。`);
    return;
  }
  selectSource({kind: isVideo ? "video" : "photo", file, name: file.name, preview: URL.createObjectURL(file)});
}

function showRole() {
  const role = roles.find((item) => item.id === roleSelect.value);
  const image = byId("role-image");
  image.hidden = !role;
  if (role) {
    image.src = role.preview;
    image.alt = role.name;
  }
  byId("role-kind").textContent = role?.kind ?? "";
  byId("role-kind").hidden = !role;
  syncControls();
}

async function loadRoles() {
  const preferred = roleSelect.value || "dot-naiwa-0204.png";
  roles = await request("/api/roles");
  roleSelect.replaceChildren(...roles.map((role) => new Option(role.name, role.id)));
  if (roles.some((role) => role.id === preferred)) roleSelect.value = preferred;
  showRole();
}

async function loadExamples() {
  const examples = await request("/api/examples");
  for (const example of examples) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "example";
    button.dataset.example = example.id;
    button.dataset.kind = "photo";
    button.setAttribute("aria-pressed", "false");
    const image = document.createElement("img");
    image.src = example.image;
    image.alt = "";
    const caption = document.createElement("span");
    caption.textContent = example.name;
    button.append(image, caption);
    button.addEventListener("click", () => {
      selectSource({kind: "photo", example: example.id, name: example.name, preview: example.image});
    });
    exampleList.append(button);

    const credit = document.createElement("li");
    const link = document.createElement("a");
    link.href = example.source;
    link.textContent = example.name;
    const license = document.createElement("a");
    license.href = example.license;
    license.textContent = example.credit;
    credit.append(link, " · ", license);
    byId("credit-list").append(credit);
  }
  if (!source && examples.length) exampleList.firstElementChild.click();
}

async function loadVideos() {
  const videos = await request("/api/video-examples");
  for (const video of videos) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.example = video.id;
    button.dataset.kind = "video";
    button.className = "example video-example";
    button.setAttribute("aria-pressed", "false");
    const name = document.createElement("strong");
    name.textContent = video.name;
    const duration = document.createElement("small");
    duration.textContent = video.duration;
    button.append(name, duration);
    button.addEventListener("click", () => {
      selectSource({kind: "video", example: video.id, name: video.name, preview: video.original});
    });
    videoList.append(button);
    const credit = document.createElement("li");
    const link = document.createElement("a");
    link.href = video.source;
    link.textContent = `${video.name} · ${video.credit}`;
    credit.append(link);
    byId("credit-list").append(credit);
  }
  if (!videos.length) videoList.textContent = "暂无示例视频，可以上传自己的视频。";
  syncControls();
}

function filterExamples(kind) {
  const photos = kind === "photo";
  byId("photos-filter").setAttribute("aria-pressed", photos);
  byId("videos-filter").setAttribute("aria-pressed", !photos);
  videoList.hidden = photos;
  exampleList.hidden = !photos;
}
byId("photos-filter").addEventListener("click", () => filterExamples("photo"));
byId("videos-filter").addEventListener("click", () => filterExamples("video"));

function segmentationLabel(segmenter) {
  return segmenter === "sam3" ? "SAM 3 分割" : "SAM 2.1 分割";
}

async function replaceVideo(fields) {
  if (!fullVideo.checked) {
    const start = byId("video-start");
    const duration = byId("video-length");
    if (!start.reportValidity() || !duration.reportValidity()) return;
    fields.set("start", start.value || "0");
    if (duration.value) fields.set("duration", duration.value);
  }
  if (source.file) fields.set("video", source.file);
  else fields.set("example", source.example);

  const working = byId("working-text");
  canvasVideo.pause();
  working.textContent = source.file ? "正在上传视频…" : "正在提交视频…";
  const submission = await request("/api/replace-video", {method: "POST", body: fields});
  while (true) {
    const job = await request(submission.job, {cache: "no-store"});
    if (job.state === "failed") throw new Error(job.error);
    if (job.state === "complete") {
      result = {video: job.result};
      const scope = fullVideo.checked ? "完整视频" : "指定片段";
      const status = [`${scope}共 ${job.frames} 帧`, `${Number(job.fps.toFixed(2))} 帧/秒`,
                      `单帧最多替换 ${job.people} 人`, segmentationLabel(job.segmenter)];
      if (submission.reused === "complete") status.push("复用已生成视频");
      else if (job.reused_frames) status.push(`复用 ${job.reused_frames} 帧人体分析`);
      if (job.empty_frames) status.push(`${job.empty_frames} 帧未检出人物，保留原画面`);
      byId("status").textContent = status.join(" · ");
      showView("result");
      showOnMobile();
      return;
    }
    if (job.phase === "queued") working.textContent = "等待前一个任务完成…";
    else if (job.phase === "export") working.textContent = "正在导出 MP4…";
    else {
      const total = job.total >= job.analyzed && job.total ? ` / ${job.total}` : "";
      const reuse = job.reused_frames ? ` · 复用 ${job.reused_frames} 帧` : "";
      working.textContent = `已分析 ${job.analyzed}${total} 帧 · 已合成 ${job.processed} 帧${reuse}`;
    }
    await new Promise((resolve) => setTimeout(resolve, 850));
  }
}

function showOnMobile() {
  if (matchMedia("(max-width: 700px)").matches) {
    canvas.closest(".canvas-card").scrollIntoView({
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
      block: "start",
    });
  }
}

async function replaceSource() {
  if (busy || !source || !roleSelect.value) return;
  const fields = new FormData();
  fields.set("role", roleSelect.value);
  fields.set("mode", document.querySelector('[name="pose"]:checked').value);
  fields.set("repair", document.querySelector('[name="repair"]:checked').value);
  busy = true;
  setIssue();
  syncControls();
  try {
    if (source.kind === "video") {
      await replaceVideo(fields);
      return;
    }
    byId("working-text").textContent = "正在检测、替换并修补背景";
    if (source.file) fields.set("photo", source.file);
    else fields.set("example", source.example);
    result = await request("/api/replace", { method: "POST", body: fields });
    const status = [`已替换 ${result.people} 人`];
    status.push(segmentationLabel(result.segmenter));
    const poseModels = result.pose_estimators;
    if (fields.get("mode") === "follow" && poseModels?.["rtmw-l"]) {
      status.push(`RTMW-L 姿态 ${poseModels["rtmw-l"]}/${result.people}`);
    }
    if (result.fallback) status.push(`${result.fallback} 人沿用素材姿态`);
    status.push(`修补区 ${(100 * result.exposed_fraction).toFixed(2)}%`);
    byId("status").textContent = status.join(" · ");
    byId("dimensions").textContent = `${result.width} × ${result.height}`;
    showView("result");
    showOnMobile();
  } catch (error) {
    setIssue(error.message);
  } finally {
    busy = false;
    syncControls();
  }
}

for (const tab of tabs) {
  tab.addEventListener("click", () => showView(tab.dataset.view));
}
document.querySelector(".tabs").addEventListener("keydown", (event) => {
  const enabled = tabs.filter((tab) => !tab.disabled && !tab.hidden);
  const current = enabled.indexOf(document.activeElement);
  const keys = {
    ArrowLeft: (current + enabled.length - 1) % enabled.length,
    ArrowRight: (current + 1) % enabled.length,
    Home: 0,
    End: enabled.length - 1,
  };
  if (!Object.hasOwn(keys, event.key)) return;
  event.preventDefault();
  const next = enabled[keys[event.key]];
  showView(next.dataset.view);
  next.focus();
});

byId("upload").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  upload(fileInput.files[0]);
  fileInput.value = "";
});
canvas.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy) canvas.classList.add("dragging");
});
canvas.addEventListener("dragleave", (event) => {
  if (!canvas.contains(event.relatedTarget)) canvas.classList.remove("dragging");
});
canvas.addEventListener("drop", (event) => {
  event.preventDefault();
  canvas.classList.remove("dragging");
  upload(event.dataTransfer.files[0]);
});
canvasImage.addEventListener("load", () => {
  if (source?.kind !== "photo") return;
  byId("dimensions").textContent = `${canvasImage.naturalWidth} × ${canvasImage.naturalHeight}`;
});
canvasImage.addEventListener("error", () => {
  if (source?.kind !== "photo") return;
  setIssue(result ? "无法读取该结果，请重新替换。" : "无法预览这张照片，请换一张图片。");
});

canvasVideo.addEventListener("loadedmetadata", () => {
  const seconds = canvasVideo.duration;
  if (Number.isFinite(seconds)) byId("dimensions").textContent = `${seconds.toFixed(1)} 秒`;
});
canvasVideo.addEventListener("error", () => {
  if (source?.kind === "video") setIssue("此浏览器无法预览这个视频。仍可提交替换，结果会导出为 MP4。");
});

roleSelect.addEventListener("change", showRole);
byId("refresh-roles").addEventListener("click", () => {
  setIssue();
  loadRoles().catch((error) => setIssue(error.message));
});
run.addEventListener("click", replaceSource);
showView("original");
syncControls();
for (const load of [loadExamples, loadVideos, loadRoles]) {
  load().catch((error) => setIssue(error.message));
}
