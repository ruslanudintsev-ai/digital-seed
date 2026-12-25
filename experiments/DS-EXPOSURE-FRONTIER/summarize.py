"""Recompute all registered metrics from saved predictions. No learner execution."""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import itertools
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
CFG = json.loads((HERE/"config.json").read_text(encoding="utf-8"))
METHODS = CFG["methods"]
PROBES = ("combination", "primitive", "k1", "k2")


def ba(y, p):
    if not all(np.any(y == c) for c in (-1, 1)):
        return None
    return float(sum(np.mean(p[y == c] == c) for c in (-1, 1))/2)


def aggregate(values):
    vals = [v for v in values if v is not None]
    return {"n": len(vals), "mean": float(np.mean(vals)) if vals else None, "worlds": values}


def contrast(a, b):
    vals = [x-y if x is not None and y is not None else None for x, y in zip(a, b)]
    good = np.array([v for v in vals if v is not None])
    out = aggregate(vals)
    out["ci95"] = None
    if len(good) >= 2:
        g = np.random.default_rng(CFG["bootstrap_seed"])
        idx = g.integers(len(good), size=(CFG["bootstrap_repeats"], len(good)))
        out["ci95"] = np.quantile(good[idx].mean(axis=1), [.025, .975]).tolist()
    return out


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def group(name):
    files = sorted((OUT/name).glob("[0-9]*.json")) if (OUT/name).exists() else []
    worlds = []
    for path in files:
        meta = json.loads(path.read_text(encoding="utf-8"))
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        worlds.append((meta, data))
    points = sorted(set(r["point"] for m, _ in worlds for r in m["records"]))
    scores = {}
    def values(t, arm, method, probe, suffix=""):
        result = []
        for meta, d in worlds:
            k = f"p_{t}_{arm}_{method}_{probe}{suffix}"
            result.append(ba(d["probe_"+probe+"_y"], d[k]) if k in d else None)
        return result
    for t in points:
        for arm in range(2):
            for m in METHODS:
                for p in PROBES:
                    scores[f"{t}/{arm}/{m}/{p}"] = aggregate(values(t, arm, m, p))
    pairs, diversity, gains, retention = {}, {}, {}, {}
    for t in points:
        for p in PROBES:
            for arm in range(2):
                for m, n in itertools.combinations(METHODS, 2):
                    pairs[f"{t}/{arm}/{p}/{n}-{m}"] = contrast(values(t, arm, n, p), values(t, arm, m, p))
            for m in METHODS:
                diversity[f"{t}/{m}/{p}"] = contrast(values(t, 0, m, p), values(t, 1, m, p))
        for arm in range(2):
            for m in METHODS:
                for p, base in (("k1", 100), ("k2", 300)):
                    if t >= base:
                        c = contrast(values(t, arm, m, p), values(base, arm, m, p))
                        c["loss_over_5pp"] = c["mean"] is not None and c["mean"] < -.05
                        retention[f"{t}/{arm}/{m}/{p}"] = c
    for a, b in ((1000, 10000), (5000, 10000), (10000, 30000)):
        if a in points and b in points:
            for arm in range(2):
                for m in METHODS:
                    for p in PROBES:
                        gains[f"{a}-{b}/{arm}/{m}/{p}"] = contrast(values(b, arm, m, p), values(a, arm, m, p))
    convergence, equal_cpu, resources = {}, {}, {}
    for arm in range(2):
        for method in METHODS:
            key = f"{arm}/{method}"
            conv, eq, res = [], {str(b): [] for b in (1, 10, 100)}, []
            for i, (meta, _) in enumerate(worlds):
                recs = [r for r in meta["records"] if r["point"] >= 1000]
                prev, hit = None, None
                for r in recs:
                    v = values(r["point"], arm, method, "combination")[i]
                    if prev is not None and prev[1] is not None and v is not None and prev[1] >= .85 and v >= .85:
                        hit = (prev[0], r)
                        break
                    prev = (r["point"], v)
                def cost(r):
                    return float(np.array(r["method_cpu_s"])[arm, METHODS.index(method)].sum())
                def wall(r):
                    return float(np.array(r["method_wall_s"])[arm, METHODS.index(method)].sum())
                if hit:
                    first, r = hit
                    conv.append({"seed": meta["seed"], "first": first, "confirm": r["point"],
                                 "labels": r["point"], "cpu_s": cost(r), "wall_s": wall(r), "censored": False})
                else:
                    last = recs[-1] if recs else None
                    conv.append({"seed": meta["seed"], "first": None, "confirm": None,
                                 "labels": last["point"] if last else meta["position"],
                                 "cpu_s": cost(last) if last else None, "wall_s": wall(last) if last else None,
                                 "censored": True})
                for b in (1, 10, 100):
                    eligible = [r for r in meta["records"] if cost(r) <= b]
                    r = eligible[-1] if eligible else None
                    eq[str(b)].append(None if r is None else {"seed": meta["seed"], "point": r["point"],
                       "cpu_s": cost(r), "accuracy": values(r["point"], arm, method, "combination")[i]})
                if meta["records"]:
                    r = meta["records"][-1]
                    res.append({"seed": meta["seed"], "point": r["point"], "cpu_s": cost(r), "wall_s": wall(r),
                       "p95_predict_update_ns": r["p95_latency_ns"][arm][METHODS.index(method)],
                       "state_bytes": r["serialized_state_bytes"][min(arm, len(r["serialized_state_bytes"])-1)],
                       "updates": r["updates_per_arm_method"]})
            convergence[key], equal_cpu[key], resources[key] = conv, eq, res
    diag = {}
    prequential = {}
    for t in points:
        for arm in range(2):
            for j, m in enumerate(METHODS):
                prequential[f"{t}/{arm}/{m}"] = aggregate([
                    ba(d["y"][:t, arm], d["pred"][:t, arm, j]) if meta["position"] >= t else None
                    for meta, d in worlds])
    if name == "dev":
        for p in PROBES:
            for kind in ("oracle", "plugin", "linear", "z_ridge"):
                vals = [ba(d["probe_"+p+"_y"], d[kind+"_"+p]) if kind+"_"+p in d else None for _, d in worlds]
                diag[f"{p}/{kind}"] = aggregate(vals)
                if kind in ("linear", "plugin", "oracle"):
                    diag[f"{p}/{kind}/disagreement"] = aggregate([
                        float(np.mean(d[kind+"_"+p] != d["probe_"+p+"_y"])) for _, d in worlds])
        for t in points:
            for arm in range(2):
                for m in ("gru", "transformer"):
                    for p in PROBES:
                        diag[f"{t}/{arm}/{m}/{p}/zero_first"] = aggregate(values(t, arm, m, p, "_zero"))
    return {"world_seeds": [m["seed"] for m, _ in worlds], "points": points, "scores": scores,
            "pair_differences": pairs, "diverse_minus_limited": diversity, "gains": gains,
            "retention_change": retention, "convergence": convergence, "equal_cpu": equal_cpu,
            "resources": resources, "diagnostics": diag, "prequential": prequential}


def pct(v):
    return "—" if v is None else f"{100*v:.2f}"


def main():
    groups = {n: group(n) for n in ("dev", "test")}
    dump(OUT/"summary.json", groups)
    decision = json.loads((OUT/"decision.json").read_text(encoding="utf-8"))
    lines = ["# DS-EXPOSURE-FRONTIER — результаты", "",
             f"Решение DEV — **{decision['status']}**, горизонт {decision.get('horizon', '—')}.",
             "Метрика — balanced accuracy в процентах. Миры имеют равный вес. "
             "Все парные интервалы и показатели по мирам сохранены в [summary.json](summary.json).", ""]
    for name, g in groups.items():
        if not g["world_seeds"]:
            lines += [f"## {name.upper()}", "NOT_RUN.", ""]
            continue
        lines += [f"## {name.upper()}", f"Миры {g['world_seeds']}.", "",
                  "| Метки | Метод | Diverse, комбинации | Limited, комбинации | Diverse, примитивы | Limited, примитивы |",
                  "|---:|---|---:|---:|---:|---:|"]
        for t in g["points"]:
            for m in METHODS:
                def s(a, p):
                    return pct(g["scores"][f"{t}/{a}/{m}/{p}"]["mean"])
                lines.append(f"| {t} | {m} | {s(0,'combination')} | {s(1,'combination')} | {s(0,'primitive')} | {s(1,'primitive')} |")
        lines += ["", "### Основной контраст на 10k", ""]
        for m in METHODS:
            c = g["diverse_minus_limited"].get(f"10000/{m}/combination")
            if c:
                ci = c["ci95"]
                lines.append(f"- {m} diverse−limited — {pct(c['mean'])} п.п., 95% ДИ "
                             + (f"[{pct(ci[0])}; {pct(ci[1])}]." if ci else "недоступен."))
        if "10000/r6/combination" in g["diverse_minus_limited"]:
            c = g["diverse_minus_limited"]["10000/r6/combination"]
            support = c["mean"] is not None and c["mean"] >= .05 and c["ci95"] is not None and c["ci95"][0] > 0
            gain = g["gains"].get("5000-10000/0/r6/combination", {})
            plateau = (c["ci95"] is not None and gain.get("ci95") is not None
                       and c["ci95"][1] <= .05 and gain["ci95"][1] <= .02)
            lines += ["", f"Критерий поддержки разнообразия R6 — {'да' if support else 'нет'}. "
                      f"Критерий локального плато R6 — {'да' if plateau else 'нет'}. "
                      "Отсутствие поддержки не доказывает предел архитектуры.", ""]
            lines += ["### Парные разности на основной пробе 10k", "",
                      "| Рука | Разность | п.п. | 95% ДИ |", "|---|---|---:|---|"]
            for a in range(2):
                for m, n in itertools.combinations(METHODS, 2):
                    v = g["pair_differences"][f"10000/{a}/combination/{n}-{m}"]
                    ci = v["ci95"]
                    lines.append(f"| {['diverse','limited'][a]} | {n}−{m} | {pct(v['mean'])} | "
                                 + (f"[{pct(ci[0])}; {pct(ci[1])}] |" if ci else "— |"))
        lines += ["", "### Удержание", "", "| Метод и рука | k1 на 100 / 10k | k2 на 300 / 10k |",
                  "|---|---:|---:|"]
        for a in range(2):
            for m in METHODS:
                def sc(t, p):
                    return pct(g["scores"].get(f"{t}/{a}/{m}/{p}", {}).get("mean"))
                lines.append(f"| {m} {['diverse','limited'][a]} | {sc(100,'k1')} / {sc(10000,'k1')} | {sc(300,'k2')} / {sc(10000,'k2')} |")
        lines += ["", "### Освоение и цена", "",
                  "Подтверждение требует двух последовательных точек ≥85% начиная с 1k. "
                  "Стоимость ниже усреднена только по подтвердившим мирам.", "",
                  "| Метод и рука | Подтверждено | Метки до подтверждения, среднее | CPU-с до подтверждения, среднее |",
                  "|---|---:|---:|---:|"]
        for key, rows in g["convergence"].items():
            hits = [r for r in rows if not r["censored"]]
            label = key.replace("0/", "diverse ").replace("1/", "limited ")
            labs = f"{np.mean([r['labels'] for r in hits]):.0f}" if hits else "—"
            cpu = f"{np.mean([r['cpu_s'] for r in hits]):.2f}" if hits else "—"
            lines.append(f"| {label} | {len(hits)}/{len(rows)} | {labs} | {cpu} |")
        lines += ["", "Неподтверждённые случаи цензурированы справа. "
                  "В summary.json приведены цены, p95, размеры состояния и последние доступные точки "
                  "в пределах 1/10/100 CPU-с для каждого мира. Сетка грубая, интерполяции нет.", ""]
        lines += ["### Равный бюджет CPU", "", "| Метод и рука | Бюджет, с | Доступно миров | "
                  "Средняя точка, метки | Фактический CPU, с | BA, % |", "|---|---:|---:|---:|---:|---:|"]
        for key, budgets in g["equal_cpu"].items():
            label = key.replace("0/", "diverse ").replace("1/", "limited ")
            for b, rows in budgets.items():
                valid = [r for r in rows if r is not None and r["accuracy"] is not None]
                av = lambda k: f"{np.mean([r[k] for r in valid]):.2f}" if valid else "—"
                acc = pct(np.mean([r["accuracy"] for r in valid])) if valid else "—"
                lines.append(f"| {label} | {b} | {len(valid)}/{len(rows)} | {av('point')} | {av('cpu_s')} | {acc} |")
        lines.append("")
        if name == "dev":
            lines += ["### Привилегированная диагностика основной пробы", ""]
            for kind in ("oracle", "plugin", "linear", "z_ridge"):
                lines.append(f"- {kind} — {pct(g['diagnostics']['combination/'+kind]['mean'])}%.")
            lines += ["", "Plug-in использует истинный Q и закон и не задаёт байесовский потолок. "
                      "Линейное приближение использует истинный z. Диагностика с нулевым первым кадром "
                      "доступна в summary.json и отражает сдвиг входа.", ""]
    lines += ["## Ограничения", "",
              "Энергия NOT_MEASURED. CPU по вызовам на Windows имеет ограниченную дискретность. "
              "Равенство меток не означает равенства вычислений и памяти. R6 использует исторический "
              "ранг 6 и резервуар 512, ridge хранит точные накопленные суммы. "
              "Новые ключи могут давать близкие z. Высокая точность линейного контроля ограничивает "
              "интерпретацию композиционного переноса. Независимый аудит POPPER ожидается. "
              "Научная новизна и интеграция не заявляются.", ""]
    (OUT/"REPORT.ru.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

