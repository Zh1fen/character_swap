const all = Array.from(document.querySelectorAll(".slides>section"));
const N = (s) => String(s).padStart(2, "0");
const clock = (s) => N(Math.floor(s / 60)) + ":" + N(s % 60);
let speaker = null,
  start = Date.now(),
  timeout,
  idx = 0;
function notice(msg) {
  const t = document.getElementById("tip");
  t.innerText = msg;
  t.classList.add("on");
  clearTimeout(timeout);
  timeout = setTimeout(() => t.classList.remove("on"), 3800);
}
function names(edit = false) {
  for (const k of ["A", "B"]) {
    let key = "role-showcase-" + k,
      person = "成员 " + k;
    try {
      person = localStorage.getItem(key) || person;
    } catch {}
    if (edit) {
      const r = prompt("请输入" + (k === "A" ? "人体感知" : "角色合成") + "讲解人的姓名", person);
      if (r !== null) person = r.trim().slice(0, 8) || "成员 " + k;
      try {
        localStorage.setItem(key, person);
      } catch {}
    }
    document.querySelectorAll('[data-person="' + k + '"]').forEach((el) => (el.textContent = person));
  }
  refresh();
}
function presenter(person) {
  return document.querySelector('.authors [data-person="' + person + '"]').textContent;
}
const parts = all.filter((s) => s.classList.contains("chapter"));
function openPart(number) {
  const chapter = parts[number - 1];
  if (chapter) Reveal.slide(all.indexOf(chapter));
}
document.querySelectorAll(".authors > div").forEach((author, i) => {
  author.setAttribute("role", "button");
  author.tabIndex = 0;
  author.onclick = () => openPart(i + 1);
  author.onkeydown = (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      e.stopPropagation();
      author.click();
    }
  };
});
function refresh() {
  if (!speaker || speaker.closed) return;
  const current = all[idx],
    doc = speaker.document;
  doc.getElementById("number").textContent =
    N(idx + 1) +
    " / " +
    N(all.length) +
    "　" +
    presenter(current.dataset.by) +
    "　建议 " +
    current.dataset.time +
    " 秒";
  doc.getElementById("title").textContent = current.dataset.title;
  doc.getElementById("cues").innerHTML = current.querySelector(".notes").innerHTML;
  const next = all[idx + 1];
  const turn = next && next.dataset.by !== current.dataset.by;
  const upcoming = doc.getElementById("next");
  upcoming.textContent = !next
    ? "已到最后一页"
    : turn
      ? "下一页换人　" + presenter(next.dataset.by) + " 接讲「" + next.dataset.title + "」"
      : "下一页　" + next.dataset.title;
  upcoming.style.color = turn ? "#ffdc52" : "";
}
function notes() {
  if (speaker && !speaker.closed) {
    speaker.focus();
    return;
  }
  speaker = window.open("", "classNotes", "popup,width=930,height=790");
  if (!speaker) {
    notice("请允许浏览器打开讲者窗口，再按 S。");
    return;
  }
  let d = speaker.document;
  d.open();
  d.write(`<!doctype html><html lang="zh"><meta charset="utf-8"><title>讲者视图</title>
 <style>body{font:20px/1.65 "Noto Sans SC","Microsoft YaHei",sans-serif;color:#e8ede9;background:#101534;margin:32px auto;padding:0 42px;max-width:1160px}header{display:flex;justify-content:space-between;color:#ffdc52}h1{font-size:32px}#next{border-top:1px solid #5f7175;padding-top:14px;color:#c5cbff}button{border:0;background:#ffdc52;color:#101534;padding:10px 20px;font:inherit;font-size:18px;cursor:pointer;margin:0 12px 15px 0}ul{padding-left:25px}details{font-size:15px;color:#b6c7c7;margin-bottom:28px}a{color:inherit}b{color:#ffdc52}summary{cursor:pointer}</style>
 <header><div id="number"></div><div id="clock"></div></header><h1 id="title"></h1><div id="cues"></div><p id="next"></p>
 <button id="prev">上一页</button><button id="forward">下一页</button><button id="play">播放或暂停</button><button id="reset">计时归零</button></html>`);
  d.close();
  d.getElementById("prev").onclick = () => Reveal.prev();
  d.getElementById("forward").onclick = () => Reveal.next();
  d.getElementById("play").onclick = toggle;
  d.getElementById("reset").onclick = () => {
    start = Date.now();
  };
  d.addEventListener("keydown", (e) => {
    if (e.key === "1" || e.key === "2") openPart(Number(e.key));
    if (["ArrowLeft", "ArrowRight", " "].includes(e.key)) {
      e.preventDefault();
      e.key === "ArrowLeft" ? Reveal.prev() : Reveal.next();
    }
  });
  start = Date.now();
  refresh();
}
setInterval(() => {
  if (speaker && !speaker.closed)
    speaker.document.getElementById("clock").textContent = clock(Math.floor((Date.now() - start) / 1000));
}, 500);
const wipe = document.querySelector(".wipe");
function move(v) {
  let x = Math.min(100, Math.max(0, v));
  wipe.style.setProperty("--x", x + "%");
  wipe.setAttribute("aria-valuenow", Math.round(x));
}
function drag(e) {
  let r = wipe.getBoundingClientRect();
  move((100 * (e.clientX - r.left)) / r.width);
}
wipe.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  wipe.setPointerCapture(e.pointerId);
  drag(e);
});
wipe.addEventListener("pointermove", (e) => {
  if (wipe.hasPointerCapture(e.pointerId)) drag(e);
});
wipe.addEventListener("touchstart", (e) => e.stopPropagation(), { passive: true });
wipe.addEventListener("keydown", (e) => {
  if (e.key.startsWith("Arrow")) {
    e.preventDefault();
    e.stopPropagation();
    move(+wipe.getAttribute("aria-valuenow") + (e.key === "ArrowLeft" ? -8 : 8));
  }
});
function toggle() {
  const v = all[idx].querySelector("video");
  if (v) v.paused ? v.play().catch(() => {}) : v.pause();
}
function flip() {
  document.querySelector(".stage").blur();
  const stage = all[idx].querySelector(".stage");
  if (stage) {
    const showPose = stage.classList.toggle("pose");
    stage.setAttribute("aria-pressed", String(showPose));
    stage.nextElementSibling.textContent = showPose
      ? "人体感知结果，10 人有可用骨架"
      : "舞台群舞合成结果，共 11 人";
  }
}
document.querySelector(".stage").onclick = flip;
document.querySelectorAll("video").forEach((v) => (v.onclick = toggle));
function slide(e) {
  idx = all.indexOf(e.currentSlide);
  let v = e.currentSlide.querySelector("video");
  if (v) {
    v.currentTime = 0;
    v.play().catch(() => {});
  }
  refresh();
}
document.addEventListener(
  "keydown",
  (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const key = e.key.toLowerCase();
    if (key === "[" || key === "]") {
      if (all[idx].contains(wipe)) move(key === "[" ? 2 : 98);
      return;
    }
    const fn = {
      1: () => openPart(1),
      2: () => openPart(2),
      s: notes,
      e: () => names(true),
      v: toggle,
      t: flip,
      h: () =>
        notice("1 / 2 切换章节　F 全屏　S 讲稿　E 姓名　V 视频　逗号和句号逐帧　O 总览　[ ] 对比　T 骨架"),
    }[key];
    if (fn) {
      e.preventDefault();
      e.stopImmediatePropagation();
      fn();
    }
  },
  true,
);
// One seek operation moves all columns because they share the same video.
function seek(video, frame) {
  const control = video.closest(".film").querySelector("input");
  const target = Math.max(1, Math.min(frame, Number(control.max)));
  video.pause();
  video.currentTime = (target - 1 + 0.05) / Number(control.dataset.rate);
}
for (const film of document.querySelectorAll(".film")) {
  const video = film.querySelector("video");
  const button = film.querySelector("button");
  const bar = film.querySelector("input");
  const output = film.querySelector("output");
  // 同一个解码帧分到左右两栏，中央 GIF 保持原生播放节奏。
  const canvas = film.querySelector("canvas");
  const ctx = canvas?.getContext("2d");
  if (canvas) {
    canvas.onclick = toggle;
    video.addEventListener("loadeddata", () => sync());
  }
  const sync = () => {
    if (ctx && video.readyState >= 2) {
      const half = video.videoWidth / 2;
      const inset = film.closest(".step") ? half * 0.1 : 0;
      for (const side of [0, 1]) {
        ctx.drawImage(video, side * half + 2 * inset, 0, half - 2 * inset, video.videoHeight,
                      side * 1280, 0, 640, 480);
      }
      canvas.classList.add("ready");
    }
    const index = Math.floor(video.currentTime * Number(bar.dataset.rate) + 0.0001) + 1;
    bar.value = Math.min(index, Number(bar.max));
    output.value = bar.value.padStart(3, "0") + " / " + bar.max.padStart(3, "0");
  };
  button.onclick = () => {
    button.blur();
    toggle();
  };
  bar.oninput = () => seek(video, Number(bar.value));
  bar.onchange = () => bar.blur();
  bar.onkeydown = (e) => {
    if (e.key.startsWith("Arrow")) {
      bar.blur();
    }
  };
  bar.addEventListener("touchstart", (e) => e.stopPropagation(), { passive: true });
  video.onpause = () => {
    button.textContent = "▶";
    sync();
  };
  video.onplay = () => {
    button.textContent = "Ⅱ";
  };
  video.onseeked = sync;
  if (video.requestVideoFrameCallback) {
    const tick = () => {
      sync();
      video.requestVideoFrameCallback(tick);
    };
    video.requestVideoFrameCallback(tick);
  } else video.ontimeupdate = sync;
}
document.addEventListener(
  "keydown",
  (e) => {
    if (e.key !== "," && e.key !== ".") return;
    const v = all[idx].querySelector("video");
    if (!v) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    const bar = v.closest(".film").querySelector("input");
    const current = Math.floor(v.currentTime * Number(bar.dataset.rate) + 0.0001) + 1;
    seek(v, current + (e.key === "." ? 1 : -1));
  },
  true,
);

names();
Reveal.on("ready", slide);
Reveal.on("slidechanged", slide);
Reveal.initialize({
  width: 1280,
  height: 720,
  margin: 0,
  minScale: 0.1,
  maxScale: 4,
  center: false,
  controls: false,
  progress: true,
  hash: true,
  transition: "fade",
  transitionSpeed: "fast",
  backgroundTransition: "none",
  disableLayout: false,
  help: false,
  autoPlayMedia: true,
  viewDistance: 3,
});
window.addEventListener("pagehide", () => {
  if (speaker && !speaker.closed) speaker.close();
});
