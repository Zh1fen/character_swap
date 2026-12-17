"""从项目根目录运行 python presentation/study/build.py，PDF 需 Playwright 与 Chromium。"""

import base64
import json
import re
import subprocess
from html import escape
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "export"
REV = "0c2ae6977cea017799c37d581e1ccb6007d3807f"
DATA = json.loads((ROOT / "samples.json").read_text())


def link(token):
    path, _, symbol = token.partition("#")
    text = subprocess.check_output(["git", "show", REV + ":" + path], cwd=ROOT).decode()
    anchor = ""
    if symbol:
        line = next(
            i
            for i, v in enumerate(text.splitlines(), 1)
            if re.match(r"^(def|class) " + symbol + r"\b", v)
        )
        anchor = "#L" + str(line)
    title = f"{Path(path).stem}.{symbol}" if symbol else path
    return f'<a title="{path}" href="https://github.com/Zh1fen/character_swap/blob/{REV}/{path}{anchor}">{title}</a>'


def asset(name):
    raw = (ROOT.parent / "media" / name).read_bytes()
    fmt = "png" if name.endswith(".png") else "jpeg"
    return f'<img alt="{name}" src="data:image/{fmt};base64,{base64.b64encode(raw).decode()}">'


def lab(name):
    if name == "mesh":
        lines = ""
        points = DATA["mesh"]
        for i in range(20):
            a, b = points[i]
            c, d = points[i + 1]
            for tri in [(a, c, b), (b, c, d)]:
                coords = " ".join(f"{x},{y}" for x, y in tri)
                lines += f'<polygon points="{coords}" fill="#ffdf75" stroke="#594718" stroke-width=".8"/>'
        return f'<figure><svg width="545" viewBox="0 0 470 182">{lines}<path d="M40 55 L252 55 L421 144" fill="none" stroke="#253cd1" stroke-width="3"/></svg><figcaption>用项目 limb_mesh 的实际输出绘制。蓝线是两段骨骼，黄色为网格。示例关节 (40,55)、(252,55)、(421,144)，三个半径为 29、22、16 像素。</figcaption></figure>'
    if name == "alpha":
        return '<div class="lab"><div style="display:flex;height:40px;gap:6px"><div style="flex:1;background:#285ca4"></div><div id="mix" style="flex:2"></div><div style="flex:1;background:#f4bc33"></div></div><label>背景<input id="alpha" type="range" value="50" aria-label="角色不透明度">角色</label><output id="rgb"></output><small>左为背景 (40,92,164)，右为奶娃示例色 (244,188,51)。中间按通道混合并四舍五入。</small></div>'
    if name == "plot":
        coords = " ".join(
            f"{30 + i * 6},{109 - row[1] * 0.49:.1f}"
            for i, row in enumerate(DATA["step"])
        )
        return f'<div class="lab"><svg viewBox="0 0 620 135"><path d="M30 11 V109 H600 M30 60 H600 M30 11 H600" stroke="#bac6dd" fill="none"/><g font-size="12" fill="#39476a"><text y="15">200</text><text y="64">100</text><text x="13" y="109">0</text><text x="30" y="128">1</text><text x="285" y="128">帧号</text><text x="587" y="128">96</text></g><polyline fill="none" points="{coords}" stroke="#2247c9" stroke-width="3"/><line id="cursor" y1="4" y2="110" stroke="#cc5500" stroke-width="2"/></svg><label>拖动查看<input type="range" id="step" min="1" max="96" value="27"></label><output id="metric"></output><small>纵轴为左右脚踝 x 坐标的绝对差，单位为像素。橙线标出当前帧。</small></div>'
    if name == "refs":
        return (
            '<div class="refs">继续阅读　<a href="https://arxiv.org/abs/1506.01497">Faster R-CNN</a>　<a href="https://huggingface.co/docs/transformers/model_doc/sam3_tracker">SAM 3 Tracker</a>　<a href="https://arxiv.org/abs/2107.03332">SimCC</a>　<a href="https://arxiv.org/abs/2109.07161">LaMa</a>　<a href="https://github.com/Zh1fen/character_swap/tree/'
            + REV
            + '/presentation">样片来源与口径</a></div>'
        )
    raise ValueError(name)


def body(lines):
    parts = []
    while lines:
        s = lines.pop(0)
        if s.startswith("@"):
            names, caption = s[1:].split("|")
            cls = "single" if "," not in names else "multi"
            parts.append(
                f'<figure><div class="{cls}">'
                + "".join(asset(n) for n in names.split(","))
                + "</div><figcaption>"
                + caption
                + "</figcaption></figure>"
            )
        elif s[0] == "%":
            parts.append(lab(s[1:]))
        elif s[0] in "|~":
            block = [s[1:]]
            while lines and lines[0].startswith(s[0]):
                block.append(lines.pop(0)[1:])
            if s[0] == "~":
                parts.append("<pre>" + escape("\n".join(block)) + "</pre>")
            else:
                parts.append("<table>")
                for i, row in enumerate(block):
                    tag = "td" if i else "th"
                    parts.append(
                        "<tr>"
                        + "".join(f"<{tag}>{escape(v)}</{tag}>" for v in row.split("|"))
                        + "</tr>"
                    )
                parts.append("</table>")
        else:
            tag = {"!": "strong", "#": "h2", ">": "aside", "=": "div"}.get(s[0], "p")
            cls = "eq" if tag == "div" else ""
            parts.append(
                f'<{tag} class="{cls}">'
                + escape(s if tag == "p" else s[1:])
                + f"</{tag}>"
            )
    return "".join(parts)


def build():
    sections = []
    menu = []
    for file in ["notes", "synthesis", "practice"]:
        for page in (ROOT / (file + ".txt")).read_text().strip().split("\n===\n"):
            lines = page.splitlines()
            owner, title, slide, code = lines.pop(0).split("|")
            i = len(sections) + 1
            menu.append(f'<option value="p{i}">{i:02}　{title}</option>')
            cls = "b" if owner.endswith(" B") else ""
            footer = "".join(map(link, code.split()))
            sections.append(
                f'<section class="{cls}" id="p{i}"><header><b>{i:02}</b><span>奶娃动作迁移　/　{owner}</span>{slide}</header><h1>{title}</h1><main>{body(lines)}</main><footer>源码　{footer}<a href="#p1">↑ 首页</a></footer></section>'
            )
    assert len(sections) == 16
    html = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>奶娃动作迁移 · 技术自学手册</title><style>'
        + (ROOT / "style.css").read_text()
        + "</style><body>"
    )
    html += (
        '<nav><a id="prev">上页</a><select aria-label="章节目录">'
        + "".join(menu)
        + '</select><a id="next">下页</a></nav>'
    )
    html += (
        "".join(sections)
        + "<script>const samples="
        + json.dumps(DATA["step"])
        + ";"
        + (ROOT / "labs.js").read_text()
        + "</script></body></html>"
    )
    OUT.mkdir(exist_ok=True)
    path = OUT / "Study.html"
    path.write_text(html)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chromium")
        p = browser.new_page(offline=True)
        p.goto(path.as_uri())
        p.evaluate(
            "async()=>{await document.fonts.ready;await Promise.all([...document.images].map(i=>i.decode()))}"
        )
        p.locator("#step").fill("45")
        assert "23.79" in p.locator("#metric").inner_text()
        p.locator("#step").fill("27")
        p.locator("#alpha").fill("100")
        assert "244, 188, 51" in p.locator("#rgb").inner_text()
        p.locator("#alpha").fill("50")
        p.emulate_media(media="print")
        gaps = p.locator("section").evaluate_all(
            "ss=>ss.map(s=>Math.floor(s.querySelector('footer').getBoundingClientRect().top-s.querySelector('main').getBoundingClientRect().bottom))"
        )
        print(gaps)
        if min(gaps) < 10:
            raise ValueError("正文与页脚间距不足")
        p.pdf(path=OUT / "Study.pdf", print_background=True, prefer_css_page_size=True)
        browser.close()


if __name__ == "__main__":
    build()
