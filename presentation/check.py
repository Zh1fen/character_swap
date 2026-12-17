"""用不联网的浏览器检查本地源码、离线导出、讲稿和视频逐帧播放。"""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent


def check(browser, path):
    errors = []
    context = browser.new_context(offline=True, viewport={"width": 1280, "height": 720})
    page = context.new_page()
    page.set_default_timeout(6000)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(path.as_uri())
    page.wait_for_function("window.Reveal && Reveal.isReady()")
    assert page.evaluate("Reveal.getTotalSlides()") == 16
    assert page.locator("section.cover img").count() == 1
    page.evaluate("Promise.all(Array.from(document.images, image => image.decode()))")
    for width, height in [(1024, 768), (1920, 1080), (1280, 720)]:
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_timeout(280)
        box = page.locator("section.cover").bounding_box()
        assert box["width"] <= width + 1 and box["height"] <= height + 1
    names = iter(["讲解人甲", "讲解人乙"])
    page.on("dialog", lambda dialog: dialog.accept(next(names)))
    page.keyboard.press("e")
    assert page.locator(".authors .name").all_text_contents() == ["讲解人甲", "讲解人乙"]
    page.locator(".authors [data-person=B]").click()
    page.wait_for_function("Reveal.getIndices().h === 8")
    page.keyboard.press("Home")
    page.wait_for_function("Reveal.getIndices().h === 0")
    with page.expect_popup() as popup:
        page.keyboard.press("s")
    speaker = popup.value
    speaker.locator("#forward").click()
    page.wait_for_function("Reveal.getIndices().h === 1")
    assert "02 / 16" in speaker.locator("#number").inner_text()
    speaker.keyboard.press("2")
    page.wait_for_function("Reveal.getIndices().h === 8")
    assert "讲解人乙" in speaker.locator("#number").inner_text()
    speaker.locator("#prev").click()
    page.wait_for_function("Reveal.getIndices().h === 7")
    assert "下一页换人" in speaker.locator("#next").inner_text()
    assert "讲解人乙" in speaker.locator("#next").inner_text()
    speaker.close()
    page.keyboard.press("1")
    page.wait_for_function("Reveal.getIndices().h === 3")
    assert page.locator(".slides > section").evaluate_all(
        "slides => slides.map(s => s.dataset.by).join('')"
    ) == "AAAAAAAABBBBBBBB"
    for role in ("A", "B"):
        assert page.locator(f'section[data-by="{role}"]').evaluate_all(
            "slides => slides.reduce((t,s) => t + Number(s.dataset.time), 0)"
        ) == 240

    for i in range(16):
        page.evaluate("i => Reveal.slide(i)", i)
        page.wait_for_timeout(370)
        slide = page.locator("section.present")
        assert slide.evaluate("s => s.scrollHeight <= 720 && s.scrollWidth <= 1280"), i + 1
        video = slide.locator("video")
        if video.count():
            page.wait_for_function("""() => {
                const v = Reveal.getCurrentSlide().querySelector('video');
                return v.currentTime > 0 && !v.paused && v.readyState >= 2;
            }""")
            if i in (14, 15):
                slide.locator("canvas.ready").wait_for(state="visible")
                assert slide.locator(".reference").evaluate("img => img.naturalWidth > 0")
                assert slide.locator(".legends span").count() == 3
                # file:// 源码页的跨文件视频不允许读回像素，单文件版可以。
                if path.name == "Show.html":
                    assert slide.locator("canvas").evaluate(
                        "c => c.getContext('2d').getImageData(1600, 240, 1, 1).data[3] === 255"
                    )
            slider = slide.locator('input[type=range]')
            frame_count = round(video.evaluate("v => v.duration") * float(slider.get_attribute("data-rate")))
            assert frame_count == int(slider.get_attribute("max")), (i, frame_count)
            slider.fill("19")
            page.wait_for_function("document.querySelector('section.present output').value.startsWith('019')")
            for key, expected in [(".", "020"), (",", "019")]:
                page.keyboard.press(key)
                page.wait_for_function(
                    "n => document.querySelector('section.present output').value.startsWith(n)", arg=expected
                )
            page.keyboard.press("v")
            assert video.evaluate("v => !v.paused")
        if i == 10:
            page.mouse.move(265, 328)
            page.mouse.down()
            page.mouse.move(130, 328)
            page.mouse.up()
            assert int(slide.locator(".wipe").get_attribute("aria-valuenow")) < 16
    page.evaluate("Reveal.slide(13)")
    page.wait_for_timeout(400)
    page.keyboard.press("t")
    assert page.locator(".stage.pose").count() == 1
    assert not errors, errors
    context.close()
    print(path.name, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="指定浏览器，如 msedge 或 chrome")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        for source in ("index.html", "export/Show.html"):
            check(browser, ROOT / source)
        browser.close()
