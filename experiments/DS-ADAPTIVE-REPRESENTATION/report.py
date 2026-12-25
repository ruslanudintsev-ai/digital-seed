"""Post-run reporting only. Reads saved outputs; never executes a learner."""
import json
from pathlib import Path
from statistics import mean, median
from analyze import METHODS, PHASES, POINTS, read_records, recovery, scores

HERE = Path(__file__).resolve().parent


def main():
    read = lambda name: json.loads((HERE / name).read_text(encoding="utf-8"))
    status, ledger = read("status.json"), read("ledger.json")
    dev = read("dev-summary.json")
    if not status["complete"] or not (HERE / "test-summary.json").exists():
        raise RuntimeError("This report requires the completed registered test")
    audit = read("checkpoint-audit.json")
    s = read("test-summary.json")
    raw = read_records(HERE / "test.jsonl.gz")
    lines = [
        "# Отчёт MENDEL — адаптивное временное представление",
        "",
        "**REVISE по соблюдению протокола. STOP для интеграции и настройки на этих test.** "
        "Оконная метрика не достигла зарегистрированного выигрыша над full и R6. "
        "Удержание и цена прошли. Трассы рестарта совпали, но проверка полноты "
        "вложенного состояния checkpoint имеет дефект. Независимая проверка POPPER ещё не выполнена.",
        "",
        "## Основание и исполнение",
        "",
        "База 9e4754f, PR36. Исходники и паспорт зафиксированы до dev в 940d7ac. "
        "Методы, seed, потоки, формулы и лимиты описаны в PREREG.ru.md и manifest.json. "
        "Все 4 dev и 16 test миров завершены. Проверка одинакового потока по SHA-256 "
        "выполнена для каждого мира. Поиск параметров не проводился.",
        "",
        "## Dev и стресс",
        "",
        "Balanced accuracy на последних 256 шагах фазы, среднее по четырём мирам.",
        "",
        "| Среда | Метод | C | D |",
        "|---|---|---:|---:|",
    ]
    for condition in ("normal", "stress"):
        for m in ("candidate", "full", "raw", "oracle"):
            vals = dev["worlds"][condition].values()
            lines.append(f"| {condition} | {m} | {mean(v[m]['C'] for v in vals):.4f} | "
                         f"{mean(v[m]['D'] for v in vals):.4f} |")
    lines += [
        "",
        "Обычный gate PASS. Raw/full ≥0,80 и оракул ≥0,85 в 4/4 мирах для каждой фазы. "
        "В стрессе первая координата C имеет rho=0,95. Те же пороги также выполнены "
        "во всех мирах. Оракул использует u только в оценщике dev. Стресс не проверяет "
        "все виды цветного шума и не устанавливает устойчивость к ним.",
        "",
        "## Heldout",
        "",
        "Средняя ошибка первых 256 меток C/D с равным весом фаз. Выигрыш равен "
        "ошибке контроля минус ошибка кандидата. Интервалы — парный bootstrap по "
        "16 мирам, 10000 выборок, seed 91377.",
        "",
        "| Метод | Ошибка C/D | Выигрыш кандидата, п.п. | 95% ДИ, п.п. | Положительных миров |",
        "|---|---:|---:|---|---:|",
    ]
    for m in METHODS:
        if m == "candidate":
            lines.append(f"| {m} | {100*s['mean_error'][m]:.3f}% | — | — | — |")
        else:
            g = s["comparisons_gain"][m]
            lo, hi = g["ci95"]
            lines.append(f"| {m} | {100*s['mean_error'][m]:.3f}% | {100*g['mean']:+.3f} | "
                         f"[{100*lo:+.3f}, {100*hi:+.3f}] | {g['positive']}/16 |")
    lines += ["", "### Парные разности по мирам", "",
              "| Seed | full, п.п. | R6, п.п. | raw, п.п. | white, п.п. |",
              "|---:|---:|---:|---:|---:|"]
    for i in range(16):
        gains = [100*s["comparisons_gain"][m]["world_differences"][i] for m in METHODS[1:]]
        lines.append(f"| {127000+i} | " + " | ".join(f"{x:+.3f}" for x in gains) + " |")
    lines += ["", "### Фазы и освоение", "",
              "Средние по мирам prequential accuracy / balanced accuracy по всей фазе.",
              "", "| Метод | A | B | C | D | A возврат | B возврат |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        cells = []
        for i in range(6):
            vals = [w[m]["phases"][str(i)] for w in s["worlds"].values()]
            cells.append(f"{mean(v['accuracy'] for v in vals):.4f} / "
                         f"{mean(v['balanced'] for v in vals):.4f}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "Выигрыш кандидата по первым 256 меткам отдельно по фазам.", "",
              "| Фаза | full | R6 | raw | white |", "|---|---:|---:|---:|---:|"]
    for f in ("C", "D"):
        lines.append(f"| {f} | " + " | ".join(
            f"{100*s['phase_gain'][f][m]['mean']:+.3f}" for m in METHODS[1:]) + " |")
    lines += ["", "Кривые C/D — средняя накопленная accuracy на первых 32/64/128/256/512/1024 метках.",
              "", "| Метод | C | D |", "|---|---|---|"]
    for m in METHODS:
        cells = []
        for i in (2, 3):
            cells.append(" / ".join(f"{mean(w[m]['phases'][str(i)]['curve'][str(n)]['accuracy'] for w in s['worlds'].values()):.4f}"
                                    for n in POINTS))
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "### Удержание и возврат", "",
              "Средние accuracy независимых проб. Прошедшие миры требуют исходную и "
              "после D accuracy ≥0,80 и падение ≤0,05 одновременно.",
              "", "| Метод | A исходная / после D / возврат | A прошли | B исходная / после D / возврат | B прошли |",
              "|---|---|---:|---|---:|"]
    for m in METHODS:
        cells = []
        for f in ("A", "B"):
            r = s["retention"][m][f]
            cells += [" / ".join(f"{mean(v[k] for v in r['worlds']):.4f}"
                                 for k in ("initial", "after_D", "return")),
                      str(r["pass_count"]) + "/16"]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "### Число меток до двух последовательных блоков ≥0,85", "",
              "Медиана среди достигших порога, в скобках число цензурированных из 16. "
              "Блок содержит 32 прогноза. Конец фазы задаёт правое цензурирование.",
              "", "| Метод | C | D | A возврат | B возврат |", "|---|---|---|---|---|"]
    for m in METHODS:
        rows = [r for r in raw if r["method"] == m]
        cells = []
        for i in (2, 3, 4, 5):
            rs = [recovery(r["phases"][i]["y"], r["phases"][i]["pred"]) for r in rows]
            observed = [v["labels"] for v in rs if not v["censored"]]
            cells.append(f"{median(observed) if observed else '—'} ({16-len(observed)})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "### Диагностика переноса", "",
              "Первые 256 меток C. Warm продолжает жизнь, fresh начинает с нуля, equal "
              "получает ту же историю наблюдений и независимые исходы A/B. "
              "Разности характеризуют readout при одинаковом представлении.",
              "", "| Метод | Warm | Fresh | Equal | Warm−fresh, п.п. | Warm−equal, п.п. |",
              "|---|---:|---:|---:|---:|---:|"]
    for m in METHODS[:2]:
        ds = [w[m]["diagnostic"] for w in s["worlds"].values()]
        cells = [f"{mean(d[k]['accuracy'] for d in ds):.4f}" for k in ("warm", "fresh", "equal")]
        cells += [f"{100*s['diagnostic_gain'][m][k]['mean']:+.3f}" for k in ("fresh", "equal")]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "Контраст с equal описывает влияние связи прежних исходов с наблюдениями "
              "на readout. Он не устанавливает преимущество оконных лаговых весов.",
              "", "## Ресурсы", "",
              "CPU включает все рабочие процессы dev, stress и test, диагностику и рестарт. "
              "RSS — максимум рабочего набора процесса по данным Windows. "
              "p95 — медиана по мирам от p95 времени predict/update основного метода "
              "на размеченном шаге. Состояние — средний размер pickle learner в конце test.",
              "", "| Метод | CPU, с | Пик RSS, MiB | Состояние, KiB | p95, мкс |",
              "|---|---:|---:|---:|---:|"]
    for m in METHODS:
        cost = ledger["methods"][m]
        state = mean(v["state_bytes"] for v in s["costs"][m]) / 1024
        lat = median(v["p95_main_predict_update_us"] for v in s["costs"][m])
        lines.append(f"| {m} | {cost['cpu']:.3f} | {cost['peak_rss']/1024**2:.2f} | "
                     f"{state:.2f} | {lat:.2f} |")
    lines += [
        "",
        f"Общий CPU {ledger['total_cpu']:.3f} с, включая {ledger['parent_cpu']:.3f} с "
        f"родительского процесса. Отношения candidate/full — CPU {status['cpu_ratio']:.4f}, "
        f"RSS {status['rss_ratio']:.4f}. Полезные массивы окна и резервуара по 128 KiB. "
        "Матрицы, счётчики, метки, RNG и накладные расходы включены в состояние или RSS. "
        "Энергия NOT_MEASURED. Мелкие пики внутри процесса учитывает счётчик ОС, "
        "точность CPU зависит от разрешения Windows.",
        "",
        "## Восстановление и ограничения",
        "",
        "После первого B в dev атомарно сохранён синтетический checkpoint вне Git. "
        "Новый процесс дал побитово одинаковые прогнозы и хеши состояния на 64 шагах. "
        "Контрольные суммы трасс находятся в dev.jsonl.gz. Повреждение, несовместимость "
        "и неполная верхнеуровневая структура проверены модульными тестами. "
        "После прогона отдельный синтетический аудит обнаружил, что снимок без "
        "вложенного learner.x с корректной контрольной суммой принимается загрузчиком. "
        f"Результат аудита — {audit['protocol_compliance']}. Это нарушение требования "
        "отклонять неполный checkpoint. Нет свидетельств, что фактический снимок был "
        "неполным. Исходный status.json сохраняет машинный STOP и успех сравнения трасс. "
        "Итог с учётом аудита — REVISE, вывод о превосходстве отсутствует. "
        "Зарегистрированные исходники и сырые результаты не менялись после обнаружения, "
        "пилот не повторялся.",
        "",
        "Окно не показало требуемых 5 п.п. выигрыша и уступило R6. Небольшой контраст "
        "с white не меняет решение. При равном качестве ускорение не установлено. "
        "Вывод ограничен заданным синтетическим законом и данным readout. "
        "На этих test не подбирать параметры, core не менять. Следующий шаг — независимый "
        "POPPER с проверкой сырых результатов и решения STOP.",
        "",
        "## Воспроизведение",
        "",
        "В чистой копии на среде из manifest.json выполнить из каталога эксперимента "
        "python -m unittest discover -s . -p test_pilot.py, затем python run.py dev "
        "и при READY_FOR_TEST — python run.py test. Исходники должны совпадать с Git HEAD. "
        "python report.py строит этот отчёт из сохранённых результатов без обучения. "
        "python audit_checkpoint.py воспроизводит проверку неполного снимка на отдельной "
        "синтетической фикстуре. Скрипты отчёта и аудита добавлены после прогона, "
        "они не меняют зарегистрированные исходники. "
        "Повторная запись результатов защищена. Сырые прогнозы находятся в dev.jsonl.gz "
        "и test.jsonl.gz, агрегаты в dev-summary.json и test-summary.json, "
        "полная ведомость запусков в ledger.json.",
        "",
    ]
    (HERE / "REPORT.ru.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
