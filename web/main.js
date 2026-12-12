const byId = (id) => document.getElementById(id);
const canvas = byId("canvas");
const canvasImage = byId("canvas-image");
const fileInput = byId("photo-file");
const roleSelect = byId("role");
const run = byId("run");
const exampleList = byId("example-list");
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
  const url = view === "original" ? source?.preview : result?.images[view];
  for (const tab of tabs) {
    const selected = tab.dataset.view === view;
    tab.setAttribute("aria-selected", selected);
    tab.tabIndex = selected ? 0 : -1;
    tab.disabled = tab.dataset.view !== "original" && !result;
    if (selected) canvas.setAttribute("aria-labelledby", tab.id);
  }
  canvasImage.hidden = !url;
  byId("empty").hidden = Boolean(url);
  if (url) {
    canvasImage.alt = labels[view];
    canvasImage.src = url;
  } else {
    canvasImage.removeAttribute("src");
  }
  const download = byId("download");
  download.hidden = view === "original" || !url;
  if (!download.hidden) {
    download.href = url;
    download.download = `角色迁移-${labels[view]}.png`;
  }
}

function syncControls() {
  run.disabled = busy || !source || !roleSelect.value;
  roleSelect.disabled = busy || !roles.length;
  for (const id of ["upload", "refresh-roles", "pose-options", "repair-options"]) {
    byId(id).disabled = busy;
  }
  for (const button of exampleList.querySelectorAll("button")) {
    button.disabled = busy;
  }
  byId("working").hidden = !busy;
  canvas.setAttribute("aria-busy", busy);
}

function selectPhoto(next) {
  if (busy) return;
  if (source?.file) URL.revokeObjectURL(source.preview);
  source = next;
  result = null;
  for (const button of exampleList.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", button.dataset.example === next.example);
  }
  byId("status").textContent = next.name;
  byId("dimensions").textContent = "";
  setIssue();
  showView("original");
  syncControls();
}

function upload(file) {
  if (!file || busy) return;
  if (file.size > 32 * 1024 * 1024) {
    setIssue("照片最大支持 32 MB。");
    return;
  }
  if (file.type && !["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    setIssue("请选择 JPG、PNG 或 WebP 照片。");
    return;
  }
  selectPhoto({ file, name: file.name, preview: URL.createObjectURL(file) });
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
    button.setAttribute("aria-pressed", "false");
    const image = document.createElement("img");
    image.src = example.image;
    image.alt = "";
    const caption = document.createElement("span");
    caption.textContent = example.name;
    button.append(image, caption);
    button.addEventListener("click", () => {
      selectPhoto({ example: example.id, name: example.name, preview: example.image });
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
  const status = byId("video-status");
  const select = byId("video-choice");
  const player = byId("video-player");
  const original = byId("video-original");
  const resultButton = byId("video-result");
  const detail = byId("video-detail");
  const credit = byId("video-credit");
  try {
    const videos = await request("/api/video-examples");
    if (!videos.length) {
      status.textContent = "服务器暂无视频示例。";
      return;
    }
    select.replaceChildren(...videos.map((video) => new Option(`${video.name} · ${video.duration}`, video.id)));
    select.disabled = false;
    original.disabled = false;

    function showVideo(version = "original") {
      const video = videos.find((item) => item.id === select.value);
      const url = video[version];
      if (!url) return;
      original.setAttribute("aria-pressed", version === "original");
      resultButton.setAttribute("aria-pressed", version === "result");
      resultButton.disabled = !video.result;
      detail.textContent = version === "result" ? "左边原片，右边黄色角色。" :
        (video.result ? "可切换到黄色角色替换对照。" : "这段目前提供原片预览。");
      credit.href = video.source;
      credit.textContent = video.credit;
      credit.hidden = false;
      player.setAttribute("aria-label", `${video.name} · ${version === "result" ? "替换对照" : "原片"}`);
      status.hidden = true;
      player.hidden = false;
      if (player.getAttribute("src") !== url) player.src = url;
    }

    player.addEventListener("error", () => {
      status.textContent = "视频加载失败，请重新选择。";
      status.hidden = false;
    });
    select.addEventListener("change", () => showVideo());
    original.addEventListener("click", () => showVideo());
    resultButton.addEventListener("click", () => showVideo("result"));
    showVideo();
  } catch (error) {
    status.textContent = error.message;
  }
}

async function replacePhoto() {
  if (busy || !source || !roleSelect.value) return;
  const fields = new FormData();
  fields.set("role", roleSelect.value);
  fields.set("mode", document.querySelector('[name="pose"]:checked').value);
  fields.set("repair", document.querySelector('[name="repair"]:checked').value);
  if (source.file) fields.set("photo", source.file);
  else fields.set("example", source.example);

  busy = true;
  setIssue();
  syncControls();
  try {
    result = await request("/api/replace", { method: "POST", body: fields });
    const status = [`已替换 ${result.people} 人`];
    status.push(result.segmenter === "sam3" ? "SAM 3 分割" : "SAM 2.1 分割");
    const poseModels = result.pose_estimators;
    if (fields.get("mode") === "follow" && poseModels?.["rtmw-l"]) {
      status.push(`RTMW-L 姿态 ${poseModels["rtmw-l"]}/${result.people}`);
    }
    if (result.fallback) status.push(`${result.fallback} 人沿用素材姿态`);
    status.push(`修补区 ${(100 * result.exposed_fraction).toFixed(2)}%`);
    byId("status").textContent = status.join(" · ");
    byId("dimensions").textContent = `${result.width} × ${result.height}`;
    showView("result");
    if (matchMedia("(max-width: 700px)").matches) {
      byId("canvas").closest(".canvas-card").scrollIntoView({
        behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
        block: "start",
      });
    }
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
  const enabled = tabs.filter((tab) => !tab.disabled);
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
  byId("dimensions").textContent = `${canvasImage.naturalWidth} × ${canvasImage.naturalHeight}`;
});
canvasImage.addEventListener("error", () => {
  setIssue(result ? "无法读取该结果，请重新替换。" : "无法预览这张照片，请换一张图片。");
});

roleSelect.addEventListener("change", showRole);
byId("refresh-roles").addEventListener("click", () => {
  setIssue();
  loadRoles().catch((error) => setIssue(error.message));
});
run.addEventListener("click", replacePhoto);
showView("original");
syncControls();
for (const load of [loadExamples, loadRoles]) {
  load().catch((error) => setIssue(error.message));
}
loadVideos();
