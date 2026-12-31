"""Run after building. Only the local static site is served."""

import csv
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


class Static(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def exercise(page, url, width):
    page.set_viewport_size({"width": width, "height": 830})
    page.goto(url, wait_until="networkidle")
    expect(page).to_have_title("Vision-X — Diabetic Retinopathy Classification")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not page.locator('input[type="file"], input[type="range"], form').count()
    assert page.locator('input[name="threshold"]').count() == 2
    assert page.locator(".grade").count() == 5
    assert page.locator(".headline dd").all_text_contents() == [
        "0.9688",
        "92.59%",
        "88.21%",
        "364",
    ]
    assert page.locator(".optic img").evaluate("img => img.naturalWidth > 0")
    if width <= 780:
        menu = page.locator(".menu")
        menu.click()
        expect(page.locator("nav a").first).to_be_focused()
        page.keyboard.press("Escape")
        expect(menu).to_be_focused()
        expect(page.locator("nav")).to_be_hidden()
        menu.click()
        page.locator('nav a[href="#model"]').click()
        expect(page.locator("nav")).to_be_hidden()
    else:
        page.locator('nav a[href="#model"]').click()
    assert page.url.endswith("#model")
    page.locator(".cta").click()
    assert page.url.endswith("#thresholds")
    expect(page.locator("#cut-1")).to_be_visible()
    page.locator("#choices label").first.click()
    for index, expected in enumerate(
        [["213", "16", "15", "120"], ["202", "27", "10", "125"]]
    ):
        if index:
            page.keyboard.press("ArrowRight")
        which = page.locator(".panel:visible")
        assert which.count() == 1
        assert which.locator(".matrix b").all_text_contents() == expected
        assert which.locator(".strip strong").all_text_contents() == (
            ["92.59%", "88.21%"] if index else ["88.89%", "93.01%"]
        )
        assert which.locator("dd").all_text_contents() == (
            ["89.84%", "82.24%", "87.11%"] if index else ["91.48%", "88.24%", "88.56%"]
        )
    with (ROOT / "results/history.csv").open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            page.locator(".epochs label").nth(i).click()
            values = [
                f"{float(row[k]):.4f}" if "loss" in k else f"{float(row[k]):.2%}"
                for k in ["train_loss", "val_loss", "train_accuracy", "val_accuracy"]
            ]
            assert page.locator("[data-epoch]:visible b").all_text_contents() == values
            assert page.locator(".active.mark").count() == 4
    for details in page.locator("details").all():
        if not details.evaluate("d => d.open"):
            details.locator("summary").click()
        assert details.evaluate("d => d.open")
    assert page.locator(".epoch-table tbody tr").count() == 5
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    for el in page.locator("a[download]").all():
        file = ROOT / el.get_attribute("href")
        with page.expect_download() as job:
            el.click()
        assert job.value.path().read_bytes() == file.read_bytes()
    for el in page.locator("a").all():
        href = el.get_attribute("href")
        if href.startswith("#"):
            assert page.locator(href).count() == 1
        elif href.startswith("https:"):
            assert href in {
                "https://github.com/deep-911/vision-x",
                "https://www.kaggle.com/datasets/mariaherrerot/aptos2019",
            }
        else:
            assert (DIST / href).is_file()
    page.locator("footer a").click()
    assert page.url.endswith("#top")
    print("Passed", width)


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Static, directory=str(DIST)))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(reduced_motion="reduce")
            page.set_default_timeout(6000)
            issues = []
            page.on("pageerror", lambda e: issues.append(str(e)))
            page.on(
                "response",
                lambda r: issues.append(r.status) if r.status >= 400 else None,
            )
            page.on(
                "request",
                lambda r: (
                    issues.append("unexpected origin")
                    if urlsplit(r.url).hostname not in {"127.0.0.1", None}
                    else None
                ),
            )
            for width in (1440, 1024, 781, 768, 390, 320):
                exercise(page, f"http://127.0.0.1:{server.server_port}/", width)
            assert not issues, issues
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
