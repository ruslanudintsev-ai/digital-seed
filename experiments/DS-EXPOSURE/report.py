import json
from pathlib import Path
p=Path(__file__).resolve().parent
s=json.loads((p/"summary.json").read_text())
def pct(x): return f"{100*x:.2f}"
def interval(x): return f"{pct(x['mean'])} [{pct(x['ci95'][0])}; {pct(x['ci95'][1])}]"
lines=["# DS-EXPOSURE · результаты","",
"Протокол [PROTOCOL.md](PROTOCOL.md), регистрация 23bdaf1, gate и тестовый lock f36d4f3. Сырые данные — dev-*.json и test-*.json. Полные интервалы и точки — [summary.json](summary.json).","",
"## Результаты","",
"Метод | Новые 100 / 1k / 10k / 100k, C1/C2 (%) | new−repeat 100k, п.п. [95%] | 10k→100k, п.п. [95%] | C4 100k (%) | Критерий",
"---|---|---|---|---|---"]
for m,v in s.items():
    vals=[pct(v["points"][str(n)]["new"]["early"]["mean"]) for n in (100,1000,10000,100000)]
    end=v["points"]["100000"]["new"]
    lines.append(f"{m} | {' / '.join(vals)} | {interval(v['diversity'])} | {interval(v['slope'])} | {pct(end['scores']['4']['mean'])} | {v['verdict']}")
lines+=["","### Temporal",""]
v=s["temporal"]
for n in (100,1000,10000,100000):
    x=v["points"][str(n)]["new"]
    lines.append(f"- {n}: C1/C2 {pct(x['early']['mean'])}%, C4 {pct(x['scores']['4']['mean'])}%, new−fresh {interval(x['minus_fresh'])} п.п., linked−unrelated {interval(x['minus_unrelated'])} п.п.; A/B до {', '.join(map(pct,x['before']))}%, после {', '.join(map(pct,x['after']))}%.")
lines.append(f"- Прирост 100→100k {interval(v['gain'])} п.п. Fresh A/B {pct(v['fresh_ab']['mean'])}%, fresh C-only {pct(v['fresh_c']['mean'])}%.")
lines+=["","## Ресурсы","","Метод | Dev CPU-с | Test CPU-с | Всего CPU-с | Консервативный peak RSS MiB","---|---:|---:|---:|---:"]
for m,v in s.items():
    lines.append(f"{m} | {v['cpu_dev']:.2f} | {v['cpu_test']:.2f} | {v['cpu_total']:.2f} | {v['peak_rss_conservative']/1024**2:.1f}")
lines+=["","CPU включает генерацию и диагностические ветви. Для test суммирован CPU двух процессов, RSS ограничен суммой их пиков. Энергия NOT_MEASURED. Время при равном качестве сравнимо только при достижении одинаковых порогов C4 и удержания. Сырые данные содержат размер состояния и число обновлений на каждой точке.","",
"## Ограничения и следующий шаг","",
"Пробы фиксированы, мир синтетический, число скрытых причин ограничено. Размеченные ветви независимы от продолжающейся пассивной жизни. Результат не устанавливает непрерывное накопление размеченных навыков или рост числа понятий. Решение об интеграции не принято. Независимая проверка POPPER ожидается. ARGON оценивает критерий и контроли перед следующим экспериментом."]
(p/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
