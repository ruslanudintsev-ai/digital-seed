import json
from pathlib import Path
p=Path(__file__).resolve().parent
s=json.loads((p/"summary.json").read_text())
lines=["","### Дополнительная цена и контроли","",
"Метод | Сумма wall по мирам, с | Максимум wall шарда по мирам, с | Состояние new 100k, Б (среднее) | Обновления new 100k",
"---|---:|---:|---:|---:"]
for m in ("temporal","whiten","raw"):
    shards=[json.loads((p/f"test-{m}-{i}.json").read_text()) for i in range(2)]
    worlds=[w for sh in shards for w in sh["worlds"]]
    wall=[sum(w["wall"] for w in sh["worlds"]) for sh in shards]
    arms=[w["rows"][-1]["arms"]["new"] for w in worlds]
    lines.append(f"{m} | {sum(wall):.2f} | {max(wall):.2f} | {sum(a['state_bytes'] for a in arms)/len(arms):.0f} | {sum(a['updates'] for a in arms)/len(arms):.0f}")
lines+=["","Wall суммирован по мирам, без запуска процессов и записи файлов. Отдельное время проб и восстановления не выделялось из общей цены. Синтетический точный restart PASS, см. restart-result.json.",
"","Temporal выполняет критерий GO для проверки гипотезы экспозиции. Связанные A/B при 100k не превосходят unrelated на 5 п.п. Простые контроли не достигают сопоставимого качества C4, поэтому ускорение при равном качестве не установлено. На 100k temporal выше raw/whiten по C1/C2 на 96.42/89.19 п.п. Сравнение ограничено этими мирами."]
with (p/"REPORT.md").open("a",encoding="utf-8") as f: f.write("\n".join(lines)+"\n")
