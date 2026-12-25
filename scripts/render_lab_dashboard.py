"""Render the local Digital Seed lab dashboard from public repository sources."""

import argparse
import html
import json
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/ruslanudintsev-ai/digital-seed/blob/main/"
STATES = {"работает": "running", "ожидает": "waiting", "завершено": "done"}


def escape(value):
    return html.escape(str(value), quote=True)


def inline(value):
    """Render the small Markdown subset used in the source tables."""
    parts = re.split(r"(\[[^\]]+\]\([^)]+\))", value)
    out = []
    for part in parts:
        match = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part)
        if match:
            label, target = match.groups()
            if target.startswith(("https://", "../", "agents/", "EXPERIMENT-")):
                out.append(f'<a href="{escape(target if target.startswith("https://") else GITHUB + quote((Path("research") / target).as_posix().replace("research/../", "")))}">{escape(label)}</a>')
            else:
                out.append(escape(label))
        else:
            out.append(escape(part.replace("**", "").replace("`", "")))
    return "".join(out)


def tables(source):
    return [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in source.splitlines() if line.strip().startswith("|")
            and not re.fullmatch(r"[|:\-\s]+", line.strip())]


def paragraphs(source):
    return [p.strip().replace("\n", " ") for p in re.split(r"\n\s*\n", source)
            if p.strip() and not p.lstrip().startswith(("#", "|", "```"))]


def badge(label, style):
    return f'<span class="badge {style}">{escape(label)}</span>'


def stage_style(label):
    if "FAIL" in label:
        return "failed"
    if "PASS" in label or "Готов" in label:
        return "done"
    if "Актив" in label:
        return "running"
    return "waiting"


def build(root=ROOT):
    research = root / "research"
    status = (research / "STATUS.md").read_text(encoding="utf-8-sig")
    backlog = (research / "EXPERIMENT-BACKLOG.ru.md").read_text(encoding="utf-8-sig")
    roles_doc = (research / "agents/README.md").read_text(encoding="utf-8-sig")
    snapshot = json.loads((research / "dashboard-status.json").read_text(encoding="utf-8-sig"))
    updated = datetime.fromisoformat(snapshot["updated_at"])
    if updated.utcoffset() is None:
        raise ValueError("Snapshot timestamp must include a timezone")

    roles = {}
    for row in tables(roles_doc):
        match = re.fullmatch(r"\[([A-Z]+)\]\(\1\.md\)", row[0])
        if match:
            role = match.group(1)
            if not (research / "agents" / f"{role}.md").is_file():
                raise ValueError(f"Missing role card: {role}")
            roles[role] = row[1]
    assignments = {}
    tasks = []
    for task in snapshot["tasks"]:
        state = task["status"]
        if state not in STATES:
            raise ValueError(f"Unknown status: {state}")
        for role in task["roles"]:
            if role not in roles or role in assignments:
                raise ValueError(f"Unknown or repeated role: {role}")
            assignments[role] = task
        names = " · ".join(task["roles"])
        tasks.append(f'<li><div><strong>{escape(task["name"])}</strong>'
                     f'<small>{escape(names)}</small></div>{badge(state, STATES[state])}</li>')
    role_rows = []
    for role, description in roles.items():
        task = assignments.get(role)
        state = task["status"] if task else "нет записи"
        role_rows.append(f'<li><div><a href="{GITHUB}research/agents/{role}.md"><strong>{role}</strong></a>'
                         f'<small>{inline(description)}</small></div>'
                         f'{badge(state, STATES.get(state, "waiting"))}</li>')

    stage_rows = []
    for row in tables(status):
        if len(row) == 4 and re.match(r"\d+\.", row[0]):
            name, state, owner, result = row
            stage_rows.append(f'<li><div><strong>{escape(name)}</strong>'
                              f'<small>{escape(owner)}</small><p>{inline(result)}</p></div>'
                              f'{badge(state, stage_style(state))}</li>')
    if not stage_rows or not roles:
        raise ValueError("Expected stage and role tables were not found")
    status_date = re.search(r"Обновлено:\s*(\d{2}\.\d{2}\.\d{4}),\s*(\d{2}:\d{2}(?::\d{2})?)(?![\d:])", status)
    if not status_date:
        raise ValueError("STATUS update timestamp was not found")
    status_format = "%d.%m.%Y %H:%M:%S" if len(status_date.group(2)) == 8 else "%d.%m.%Y %H:%M"
    status_iso = datetime.strptime(" ".join(status_date.groups()), status_format).replace(
        tzinfo=updated.tzinfo).isoformat()

    reports = []
    paths = [*research.glob("MINIGRID-ELIGIBILITY-V2-ARCHIVE.ru.md"),
             *research.glob("MINIGRID-EXPOSURE-SCALE-ARCHIVE.ru.md"),
             *research.glob("MINIGRID-TRANSFORMER-CONTROL-ARCHIVE.ru.md"),
             *(root / "experiments").glob("DS-E014-*/REPORT.md"),
             *(root / "experiments").glob("DS-BENCH*/REPORT.md"),
             *(root / "experiments").glob("DS-E015-*/REPORT.md"),
             *(root / "experiments").glob("DS-E016-*/REPORT.md"),
             *(root / "experiments").glob("DS-E017-*/REPORT.md"),
             *(root / "experiments").glob("DS-R6-PLATEAU-A2/results/REPORT.ru.md")]
    for path in sorted(paths):
        source = path.read_text(encoding="utf-8-sig")
        summary = paragraphs(source)[0]
        if len(summary) > 400:
            summary = summary[:400].rsplit(" ", 1)[0] + "…"
        review = re.search(r"(?im)^## Независимая проверка POPPER[^\n]*\n\s*(PASS|FAIL|REVISE)", source)
        review_badge = badge("POPPER · " + review.group(1),
                             "done" if review.group(1) == "PASS" else "failed") if review else ""
        if path.parent.parent.name == "DS-R6-PLATEAU-A2":
            review_badge = badge("POPPER · PASS / REVISE", "waiting")
        measurements = ""
        rows = tables(source)
        if len(rows) > 1:
            head = "".join(f"<th>{escape(c)}</th>" for c in rows[0])
            body = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>"
                           for row in rows[1:5])
            measurements = (f'<details><summary>Выдержка измерений</summary><div class="scroll">'
                            f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div></details>')
        url = GITHUB + quote(path.relative_to(root).as_posix())
        label = "MiniGrid E020 eligibility v2" if path.name == "MINIGRID-ELIGIBILITY-V2-ARCHIVE.ru.md" else path.parent.name
        if path.name == "MINIGRID-EXPOSURE-SCALE-ARCHIVE.ru.md":
            label = "MiniGrid exposure scale"
            review_badge = badge("POPPER · PASS / BUDGET_STOP", "done")
        if path.name == "MINIGRID-TRANSFORMER-CONTROL-ARCHIVE.ru.md":
            label = "MiniGrid Transformer control"
            review_badge = badge("POPPER · PASS / descriptive", "done")
        reports.append(f'<li><div><a href="{escape(url)}"><strong>{escape(label)}</strong></a>'
                       f' {review_badge}<p>{inline(summary)}</p>{measurements}</div></li>')
    latest_resources = "Нет документированных замеров."
    archive = research.parent / "experiments/DS-R6-PLATEAU-A2/ARCHIVE.ru.md"
    for path in sorted((root / "experiments").glob("DS-E014-*/REPORT.md"), reverse=True):
        source = path.read_text(encoding="utf-8-sig")
        section = re.search(r"(?im)^## [^\n]*ресурс[^\n]*\n([\s\S]*?)(?=^## |\Z)", source)
        if section:
            candidates = paragraphs(section.group(1))
            measured = next((p for p in candidates if "CPU" in p and "RSS" in p), None)
            if measured:
                latest_resources = f'{path.parent.name}: {measured}'
                break
            # Some reports document resources in a table.
            table_rows = tables(section.group(1))
            if table_rows and any("CPU" in cell for cell in table_rows[0]):
                latest_resources = f'{path.parent.name}: ' + " · ".join(table_rows[0]) + " | " + " · ".join(table_rows[1])
                break
    if archive.is_file():
        source = archive.read_text(encoding="utf-8")
        measured = next((p for p in paragraphs(source) if "CPU-с" in p and "RSS" in p), None)
        if measured:
            latest_resources = "R6 plateau A2: " + measured
    eligibility_archive = research / "MINIGRID-ELIGIBILITY-V2-ARCHIVE.ru.md"
    if eligibility_archive.is_file():
        source = eligibility_archive.read_text(encoding="utf-8-sig")
        measured = next((p for p in paragraphs(source) if "CPU-с" in p and "RSS" in p), None)
        if measured:
            latest_resources = "MiniGrid eligibility v2: " + measured
    scale_archive = research / "MINIGRID-EXPOSURE-SCALE-ARCHIVE.ru.md"
    if scale_archive.is_file():
        source = scale_archive.read_text(encoding="utf-8-sig")
        measured = next((p for p in paragraphs(source) if "CPU-с" in p and "Supervisor" in p), None)
        if measured:
            latest_resources = "MiniGrid exposure scale: " + measured
    transformer_archive = research / "MINIGRID-TRANSFORMER-CONTROL-ARCHIVE.ru.md"
    if transformer_archive.is_file():
        source = transformer_archive.read_text(encoding="utf-8-sig")
        measured = next((p for p in paragraphs(source) if "CPU-с" in p and "RSS" in p), None)
        if measured:
            latest_resources = "MiniGrid Transformer control: " + measured
    priorities = re.findall(r"(?m)^\d+\.\s+(.+)$", backlog)
    priority_html = "".join(f"<li>{inline(p)}</li>" for p in priorities)
    snapshot_label = updated.strftime("%d.%m.%Y %H:%M")
    return TEMPLATE.replace("@@SNAPSHOT@@", escape(snapshot_label)).replace(
        "@@TIME@@", escape(snapshot["updated_at"])).replace("@@OWNER@@", escape(snapshot["owner"])).replace(
        "@@STATUS_TIME@@", escape(status_iso)).replace("@@STATUS_LABEL@@", escape(" ".join(status_date.groups()))).replace(
        "@@TASKS@@", "".join(tasks)).replace("@@ROLES@@", "".join(role_rows)).replace(
        "@@STAGES@@", "".join(stage_rows)).replace("@@REPORTS@@", "".join(reports)).replace(
        "@@RESOURCES@@", inline(latest_resources)).replace("@@PRIORITIES@@", priority_html)


TEMPLATE = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Digital Seed — лаборатория</title>
<style>
:root{color-scheme:light;--bg:#f3f5f7;--paper:#fff;--ink:#182a36;--muted:#516574;--line:#dce3e8;--accent:#176b69}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1200px;margin:auto;padding:24px}a{color:#126260;text-underline-offset:3px}a:hover{color:#093c3b}
header{background:#17363d;color:#fff;border-radius:16px;padding:26px 30px;margin-bottom:18px}
.eyebrow{font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:#a9ded5;font-weight:700}
h1{font-size:clamp(28px,4vw,44px);line-height:1.1;margin:8px 0}header p{margin:8px 0;color:#d6e9e8}
nav{display:flex;flex-wrap:wrap;gap:8px 18px;margin-top:16px}nav a{color:#b9e9df}
.grid{display:grid;grid-template-columns:1.3fr 1fr;gap:16px;align-items:start}
section{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin-bottom:16px;min-width:0}
h2{font-size:21px;margin:0 0 8px}p{margin:5px 0;color:var(--muted)}small{display:block;color:var(--muted);font-size:13px}
ul.rows{padding:0;margin:0;list-style:none}.rows>li{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;padding:11px 0;border-bottom:1px solid var(--line)}
.rows>li:last-child{border-bottom:0}.rows>li>div{min-width:0}.rows p{font-size:14px}
.badge{display:inline-block;white-space:nowrap;border-radius:20px;padding:3px 9px;font-size:12px;font-weight:650}
.running{background:#d9eeeb;color:#125d55}.waiting{background:#e9edf2;color:#45586b}.done{background:#e0efdf;color:#285d30}.failed{background:#fae4df;color:#8c3020}
.stamp{font-size:13px}.stale{color:#ffe09b;font-weight:650}.muted{color:var(--muted)}details summary{cursor:pointer;font-weight:650}ol{padding-left:22px}ol li{margin:8px 0}
footer{color:var(--muted);font-size:13px;padding:2px 4px 20px}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:13px;margin:8px 0}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
@media(max-width:760px){main{padding:12px}.grid{grid-template-columns:1fr;gap:0}header{padding:20px}section{padding:15px}.rows>li{gap:8px}}
@media(max-width:390px){.rows>li{flex-wrap:wrap}}
</style>
</head>
<body><main>
<header>
<div class="eyebrow">Digital Seed · исследовательская лаборатория</div>
<h1>Панель владельца</h1>
<p>Владелец · @@OWNER@@</p>
<p class="stamp">Рабочий снимок · обновлено <time data-updated="@@TIME@@">@@SNAPSHOT@@</time> · Екатеринбург <span class="age"></span></p>
<nav aria-label="Разделы"><a href="#work">Работа</a><a href="#stages">Этапы</a><a href="#reports">Отчёты</a><a href="https://github.com/ruslanudintsev-ai/digital-seed/blob/main/research/STATUS.md">STATUS</a></nav>
</header>
<div class="grid">
<div>
<section id="work"><h2>Текущая работа</h2><p>Назначения по снимку. Одна задача может объединять несколько ролей.</p><ul class="rows">@@TASKS@@</ul></section>
<section id="stages"><h2>Ключевые этапы</h2>
<p class="stamp">STATUS · обновлено <time data-updated="@@STATUS_TIME@@">@@STATUS_LABEL@@</time> · <span class="age"></span> <a href="https://github.com/ruslanudintsev-ai/digital-seed/blob/main/research/STATUS.md">Источник</a></p>
<ul class="rows">@@STAGES@@</ul></section>
</div>
<div>
<section><h2>Роли лаборатории</h2><p>Штатные специализации. Статус отражает последнее назначение, число запущенных сессий неизвестно.</p><ul class="rows">@@ROLES@@</ul></section>
<section><h2>Ресурсы</h2><p>Последние доступные замеры из отчёта.</p><p>@@RESOURCES@@</p><p><strong>Энергия</strong> · не измерена в показанной сводке</p></section>
</div>
</div>
<section id="reports"><h2>Результаты экспериментов</h2><p>Выдержки из отчётов. Полные условия, PASS/FAIL и ограничения доступны по ссылкам.</p><ul class="rows">@@REPORTS@@</ul></section>
<section><details><summary>Очередь исследований</summary><ol>@@PRIORITIES@@</ol><a href="https://github.com/ruslanudintsev-ai/digital-seed/blob/main/research/EXPERIMENT-BACKLOG.ru.md">Исходный backlog</a></details></section>
<footer>Статическая сводка по записанным данным. <a href="https://github.com/ruslanudintsev-ai/digital-seed/blob/main/research/STATUS.md">STATUS</a> · <a href="https://github.com/ruslanudintsev-ai/digital-seed/blob/main/research/agents/README.md">Описание ролей</a></footer>
</main>
<script>
document.querySelectorAll('time[data-updated]').forEach(function(t){
  var age=Date.now()-Date.parse(t.dataset.updated), label=t.parentElement.querySelector('.age');
  if(!label || !Number.isFinite(age)) return;
  if(age>3600000){label.textContent='· данные устарели';label.classList.add('stale')}
  else if(age<0){label.textContent='· проверьте время снимка'}
});
</script>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the committed HTML without writing")
    args = parser.parse_args()
    output = ROOT / "research/dashboard.html"
    rendered = build()
    if args.check:
        if not output.exists() or output.read_text(encoding="utf-8") != rendered:
            raise SystemExit("Dashboard is out of date; run the renderer")
    else:
        output.write_bytes(rendered.encode("utf-8"))


if __name__ == "__main__":
    main()
