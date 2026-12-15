"""打包单文件演示，按需从同一份幻灯片和讲者备注导出 PDF。"""
import argparse
import base64
import mimetypes
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "export"


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def inline_media(match):
    attribute, path = match.groups()
    mime = mimetypes.guess_type(path)[0]
    if not mime or not mime.startswith(("video/", "image/")):
        raise ValueError(path)
    encoded = base64.b64encode((ROOT / path).read_bytes()).decode("ascii")
    return f'{attribute}="data:{mime};base64,{encoded}"'


def bundle(html):
    for css in ("vendor/reveal.css", "style.css"):
        html = html.replace(f'<link rel="stylesheet" href="{css}">', f"<style>{read(css)}</style>")
    for js in ("vendor/reveal.js", "live.js"):
        code = read(js).split("//# sourceMappingURL=")[0]
        html = html.replace(f'<script src="{js}"></script>', f"<script>{code}\n</script>")
    license_text = read("vendor/LICENSE")
    html = html.replace("<head>", f"<head>\n<!-- reveal.js 5.2.1\n{license_text}-->")
    return re.sub(r'(src|poster)="(media/[^"]+)"', inline_media, html)


def pdf_exports(html, channel):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=channel)
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 720})
        page.goto(html.as_uri())
        page.wait_for_function("window.Reveal && Reveal.isReady()")
        # 用 DOM 读取讲稿，避免在讲稿和放映文件里维护两份台词。
        notes = page.locator(".slides > section").evaluate_all("""slides => slides.map(s => ({
            heading: s.dataset.title,
            duration: s.dataset.time + " 秒",
            speech: s.querySelector(".notes li").textContent,
            cue: s.querySelector(".notes li b")?.textContent || "",
            owner: s.dataset.by
        }))""")
        page.goto((ROOT / "guide.template.html").as_uri())
        page.evaluate("""rows => {
            for (const field of ['heading','duration','speech','cue']) {
                const slots = document.querySelectorAll('[data-'+field+']');
                if (slots.length !== rows.length) throw Error('讲稿与页数不一致');
                for (const slot of slots) {
                    const row = rows[Number(slot.dataset[field]) - 1];
                    if (slot.closest("article").dataset.owner !== row.owner) throw Error('讲者不一致');
                    slot.textContent = row[field];
                }
            }
        }""", notes)
        page.evaluate("async () => { await document.fonts.ready; }")
        if page.locator("article").evaluate_all(
            "pages => pages.some(p => p.lastElementChild.previousElementSibling.getBoundingClientRect().bottom > p.querySelector('footer').getBoundingClientRect().top)"
        ):
            raise ValueError("讲稿与页脚重叠")
        page.pdf(path=OUT / "Talk.pdf", print_background=True, prefer_css_page_size=True)

        for owner in ("A", "B"):
            pages = page.locator("article").evaluate_all("""(sheets, owner) =>
                sheets.flatMap((s, i) => !s.dataset.owner || s.dataset.owner === owner ? [i+1] : [])
            """, owner)
            page.pdf(
                path=OUT / f"Talk-{owner}.pdf",
                page_ranges=",".join(map(str, pages)),
                print_background=True,
                prefer_css_page_size=True,
            )

        # 直接排版静态页，避免 reveal.js 的打印样式把一页拆成多页。
        source = read("index.html")
        source = re.sub(r'<script src="[^"]+"></script>', "", source)
        source = source.replace('<link rel="stylesheet" href="vendor/reveal.css">', "")
        source = source.replace("<body>", '<body class="static">')
        source = re.sub(r'<video\s[^>]*poster="([^"]+)"[^>]*></video>', r'<img src="\1">', source)
        page.set_content(source)
        page.evaluate("async () => { await document.fonts.ready; await Promise.all(Array.from(document.images, i => i.decode())) }")
        if page.locator(".slides > section").evaluate_all(
            "pages => pages.some(s => s.scrollHeight > s.clientHeight || s.scrollWidth > s.clientWidth)"
        ):
            raise ValueError("静态幻灯片超出了画布")
        page.pdf(path=OUT / "Slides.pdf", print_background=True, prefer_css_page_size=True)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="同时导出幻灯片与讲稿 PDF")
    parser.add_argument("--channel", help="指定浏览器，如 msedge 或 chrome")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    target = OUT / "Show.html"
    target.write_text(bundle(read("index.html")), encoding="utf-8", newline="\n")
    if args.pdf:
        pdf_exports(target, args.channel)
    print(f"已导出到 {OUT}")
