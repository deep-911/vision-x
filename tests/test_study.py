import csv
import json
import unittest
from html.parser import HTMLParser
from pathlib import Path

import build

ROOT = Path(__file__).resolve().parents[1]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if "id" in fields:
            assert fields["id"] not in self.ids
            self.ids.add(fields["id"])
        if tag in ("img", "a", "script", "link"):
            self.links.add(fields.get("src") or fields["href"])


class CheckStudy(unittest.TestCase):
    def test_reproducible_build(self):
        data = {k: build.read(k) for k in build.FILES}
        html = build.render(data)
        self.assertNotIn("%%", html)
        self.assertEqual(html, (build.OUT / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(html.count('name="threshold"'), 2)
        self.assertIn(str(data["thresholds_test"][1]["Threshold"]), html)
        for k in build.FILES:
            file = k + ".csv"
            self.assertEqual(
                (build.OUT / "results" / file).read_bytes(),
                (build.DATA / file).read_bytes(),
            )
            with (build.DATA / file).open() as f:
                rows = list(csv.DictReader(f))
                self.assertLessEqual(len(rows), 5)
                self.assertFalse(
                    set(rows[0]).intersection({"image_hash", "id_code", "filename"})
                )
        allowed = {
            "index.html",
            "vision-x.css",
            "vision-x.js",
            "retina.webp",
            "mark.svg",
        }
        allowed.update("results/" + name + ".csv" for name in build.FILES)
        actual = {
            p.relative_to(build.OUT).as_posix()
            for p in build.OUT.rglob("*")
            if p.is_file()
        }
        self.assertEqual(allowed, actual)
        links = Links()
        links.feed(html)
        for link in links.links:
            if link.startswith("#"):
                self.assertIn(link[1:], links.ids)
            elif not link.startswith("https://"):
                self.assertIn(link, actual)

    def test_clean_notebooks(self):
        files = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(files), 3)
        for path in files:
            content = path.read_text(encoding="utf8")
            self.assertNotIn("image/png", content)
            self.assertNotIn("data:image", content)
            for cell in json.loads(content)["cells"]:
                self.assertFalse(cell.get("attachments"))
                self.assertFalse(cell.get("outputs"))
                self.assertIsNone(cell.get("execution_count"))
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), path.name, "exec")


if __name__ == "__main__":
    unittest.main()
