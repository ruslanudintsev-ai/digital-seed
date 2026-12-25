import json
import shutil
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from scripts.render_lab_dashboard import ROOT, build


class DashboardHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.pages = 0
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        self.pages += tag == "html"
        self.ids.update(value for key, value in attrs if key == "id")


class LabDashboardTest(unittest.TestCase):
    def test_render_and_source_updates(self):
        rendered = build()
        self.assertEqual(rendered, (ROOT / "research/dashboard.html").read_text(encoding="utf-8"))
        self.assertEqual(rendered, build())
        page = DashboardHTML()
        page.feed(rendered)
        self.assertEqual(page.pages, 1)
        self.assertTrue({"work", "stages", "reports"} <= page.ids)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            research = root / "research"
            research.mkdir()
            for name in ("STATUS.md", "EXPERIMENT-BACKLOG.ru.md", "dashboard-status.json"):
                shutil.copy(ROOT / "research" / name, research / name)
            shutil.copytree(ROOT / "research/agents", research / "agents")
            for report in (ROOT / "experiments").glob("DS-E014-*/REPORT.md"):
                destination = root / report.relative_to(ROOT)
                destination.parent.mkdir(parents=True)
                shutil.copy(report, destination)
            snapshot_path = research / "dashboard-status.json"
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8-sig"))
            snapshot["tasks"][0]["name"] = "<проверка>"
            snapshot["tasks"][0]["status"] = "ожидает"
            snapshot_path.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
            report = next((root / "experiments").glob("DS-E014-*/REPORT.md"))
            source = report.read_text(encoding="utf-8-sig")
            title, rest = source.split("\n", 1)
            report.write_text(title + "\n\nНовая запись отчёта.\n\n" + rest, encoding="utf-8")
            changed = build(root)
            self.assertIn("&lt;проверка&gt;", changed)
            self.assertIn("Новая запись отчёта.", changed)
            self.assertNotIn("<проверка>", changed)
            self.assertNotEqual(rendered, changed)
            status_path = research / "STATUS.md"
            status = status_path.read_text(encoding="utf-8")
            import re
            status = re.sub(r"Обновлено:\s*\d{2}\.\d{2}\.\d{4},\s*\d{2}:\d{2}(?::\d{2})?",
                            "Обновлено: 25.12.2026, 17:00:28", status, count=1)
            status_path.write_text(status, encoding="utf-8")
            self.assertIn('data-updated="2026-12-25T17:00:28+05:00"', build(root))


if __name__ == "__main__":
    unittest.main()
