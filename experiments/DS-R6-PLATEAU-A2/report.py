"""Independent prediction audit and preregistered paired world bootstrap."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import time
import tempfile
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CFG = json.loads((HERE/"config.json").read_text(encoding="utf-8"))
POINTS = (100, 300, 1000, 5000, 10000)
PRIMARY = (
    ("full_B", "native"), ("full_b", "full_U"),
    ("full_B_tanh", "full_B"), ("full_ab", "full_b"))
SECONDARY = (
    ("full_U", "full_B"), ("res_U", "res_B"),
    ("full_U", "full_P"), ("full_U", "full_H"),
    ("res_b", "res_U"), ("full_b", "res_b"), ("full_U", "res_U"),
    ("full_B_tanh", "full_B_linear"), ("full_avg", "full_b"),
    ("scaled_B", "res_B"), ("scaled_U", "res_U"),
) + tuple(("full_"+x+"_tanh", "full_"+y) for x in ("B", "U", "b", "ab")
          for y in (x, x+"_linear"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    from safety import write_new
    write_new(path, obj)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recompute(y, p):
    if len(y) != len(p) or set(np.unique(y)) != {-1, 1} or not np.isin(p, [-1, 1]).all():
        raise ValueError("invalid prediction or missing class")
    return float(sum(np.count_nonzero(p[y == k] == k) / np.count_nonzero(y == k)
                     for k in (-1, 1)) / 2)


def audit(split, seed):
    folder = OUT / split / str(seed)
    meta = read(folder / "result.json")
    path = folder / "predictions.npz"
    if meta["status"] != "PASS" or meta["npz_sha256"] != sha(path):
        raise ValueError("incomplete or changed world")
    data = meta["result"]
    with np.load(path, allow_pickle=False) as z:
        for point in POINTS:
            row = data["snapshots"][str(point)]
            for group, methods in row["metrics"].items():
                y = z["probe/"+group+"/y"]
                for method, value in methods.items():
                    actual = recompute(y, z[f"{point}/{group}/{method}"])
                    if abs(actual-value) > 1e-14:
                        raise ValueError(f"metric mismatch {seed}/{point}/{group}/{method}")
            for name in ("B", "U", "P", "H", "c", "t", "reservoir_x", "reservoir_y",
                         "reservoir_indices", "weight", "bias"):
                if not np.isfinite(z[f"{point}/{name}"]).all():
                    raise ValueError("nonfinite snapshot")
        y, p = z["online/y"], z["online/native"]
        for interval, value in data["online_ba"].items():
            lo, hi = map(int, interval.split("-"))
            if abs(recompute(y[lo-1:hi], p[lo-1:hi])-value) > 1e-14:
                raise ValueError("online metric mismatch")
    return data


def aggregate(worlds):
    # Calibration repeats DEV rows solely to measure report cost.
    if len(worlds) != 8:
        raise ValueError("eight rows required")
    indices = np.random.default_rng(96199).integers(0, 8, size=(10000, 8))
    def interval(values, contrast=False):
        v = np.asarray(values, dtype=float)
        if not np.isfinite(v).all() or v.shape != (8,):
            raise ValueError("invalid world")
        lo, hi = np.percentile(v[indices].mean(axis=1), [2.5, 97.5], method="linear")
        mean = float(v.mean())
        out = {"mean": mean, "ci95": [float(lo), float(hi)], "worlds": v.tolist()}
        if contrast:
            out["decision"] = ("SUPPORTED" if mean >= 1 and lo > 0 else
                               "NO_SUPPORT_AT_1PP" if hi < 1 else "UNRESOLVED")
        return out
    def metric(point, group, method):
        return np.array([w["snapshots"][str(point)]["metrics"][group][method] for w in worlds])*100
    out = {"absolute_ba_percent": {}, "primary_pp": {}, "secondary_pp": {},
           "retention_pp": {}, "early_native_minus_raw_pp": {}, "online_ba_percent": {}}
    for point in POINTS:
        for group, methods in worlds[0]["snapshots"][str(point)]["metrics"].items():
            key = f"{point}/{group}"
            out["absolute_ba_percent"][key] = {m: interval(metric(point, group, m)) for m in methods}
    for group in ("combination", "primitive"):
        for a, b in PRIMARY:
            out["primary_pp"][f"{group}/{a}-{b}"] = interval(
                metric(10000, group, a)-metric(10000, group, b), True)
        for a, b in SECONDARY:
            out["secondary_pp"][f"{group}/{a}-{b}"] = interval(
                metric(10000, group, a)-metric(10000, group, b), True)
        out["early_native_minus_raw_pp"][group] = interval(
            metric(100, group, "native")-metric(100, group, "full_b"), True)
    for group, base in (("k1", 100), ("k2", 300)):
        for point in POINTS:
            if point < base:
                continue
            delta = metric(point, group, "native")-metric(base, group, "native")
            entry = interval(delta, True)
            entry["loss_over_5pp_worlds"] = [i for i, x in enumerate(delta) if x < -5]
            out["retention_pp"][f"{group}/{point}"] = entry
    for key in worlds[0]["online_ba"]:
        out["online_ba_percent"][key] = interval([w["online_ba"][key]*100 for w in worlds])
    out["storage_bytes"] = {
        str(p): {k: [w["snapshots"][str(p)][k] for w in worlds]
                 for k in ("full_n", "reservoir_n", "state_pickle_bytes",
                           "history_bytes_used", "history_bytes_allocated")}
        for p in POINTS}
    out["nonlinear_interpretation"] = {}
    for group in ("combination", "primitive"):
        primary = out["primary_pp"][group+"/full_B_tanh-full_B"]
        control = out["secondary_pp"][group+"/full_B_tanh-full_B_linear"]
        out["nonlinear_interpretation"][group] = (
            "SUPPORTED_IN_FIXED_CLASS" if primary["decision"] == control["decision"] == "SUPPORTED"
            else "UNRESOLVED")
    out["energy"] = "NOT_MEASURED"
    return out


def render(summary, seeds):
    lines = ["# DS-R6-PLATEAU-A2 — результаты", "",
             "Синтетические миры TEST, diverse. Ранг 6 задан историческим протоколом.",
             "Проверяемая способность — перенос сенсорного закона с удержанием ранних навыков.",
             "Метрика BA, миры равновесны. Интервалы 95% по парному bootstrap миров, без поправки на множественность.",
             "", "## Первичные контрасты на сочетаниях, 10k", "",
             "| Контраст | Среднее, п.п. | ДИ | Решение | Разности по мирам, п.п. |",
             "|---|---:|---|---|---|"]
    for a, b in PRIMARY:
        v = summary["primary_pp"][f"combination/{a}-{b}"]
        lines.append(f"| {a} − {b} | {v['mean']:.3f} | [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] | "
                     f"{v['decision']} | {', '.join(f'{x:.3f}' for x in v['worlds'])} |")
    lines += ["", "Порядок миров — " + ", ".join(map(str, seeds)) + ".",
              "Поддержка требует среднего ≥1 п.п. и нижней границы >0. Верхняя граница <1 п.п. означает отсутствие поддержки эффекта заданного размера.",
              "", "## Абсолютная BA на сочетаниях, 10k", "",
              "| Readout | BA, % | ДИ |", "|---|---:|---|"]
    for name, v in summary["absolute_ba_percent"]["10000/combination"].items():
        lines.append(f"| {name} | {v['mean']:.3f} | [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] |")
    lines += ["", "## Вторичные контрасты на сочетаниях", "",
              "| Контраст | Среднее, п.п. | ДИ |", "|---|---:|---|"]
    for key, v in summary["secondary_pp"].items():
        if key.startswith("combination/"):
            lines.append(f"| {key.split('/')[1]} | {v['mean']:.3f} | [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] |")
    lines += ["", "## Раннее качество и удержание native", ""]
    for group, v in summary["early_native_minus_raw_pp"].items():
        lines.append(f"- Native − raw при 100, {group} — {v['mean']:.3f} п.п. "
                     f"[{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}].")
    for key, v in summary["retention_pp"].items():
        group, point = key.split("/")
        absolute = summary["absolute_ba_percent"][point+"/"+group]["native"]["mean"]
        lines.append(f"- {key} — BA {absolute:.3f}%, изменение {v['mean']:.3f} п.п. "
                     f"[{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}], "
                     f"потеря >5 п.п. в {len(v['loss_over_5pp_worlds'])} мирах.")
    lines += ["", "## Дополнительные проверки", "",
              "Все абсолютные BA, вторичные контрасты, интервалы и разности по мирам сохранены в summary.json.",
              "Раннее преимущество native над raw при 100 метках приведено в early_native_minus_raw_pp.",
              "Удержание сравнивается с 100 для k1 и 300 для k2. Потери более 5 п.п. отмечены по мирам в retention_pp.",
              "Online BA отделена от frozen-probe BA. Метрики независимо пересчитаны из архивных прогнозов.",
              "Контроль линейного расширения обязателен для интерпретации нелинейного выигрыша.",
              "", "## Ограничения и следующий шаг", "",
              "Полная история использует больше меток и меньший относительный штраф. scaled_B и scaled_U проверяют альтернативу с равным λ/n.",
              "Разность raw и bU характеризует доступный линейный сигнал при данном штрафе. Контроли ранга не уравнивают информативность признаков.",
              "Выигрыш двух кадров может отражать усреднение шума. Выбранные случайные признаки не исчерпывают нелинейные чтения.",
              "Энергия NOT_MEASURED. Свежие нейросети не обучались. Интеграция в core не разрешена.",
              "Следующий шаг — независимая проверка POPPER и выбор не более одной гипотезы для новых миров.",
              ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args(argv)
    if args.calibrate:
        # Eight full archive reads, with DEV repetition solely for resource calibration.
        # Time audit separately from eight-row aggregation and output rendering.
        seeds = CFG["dev"]
        t0, c0 = time.perf_counter(), time.process_time()
        rows = [audit("dev", seeds[i % 3]) for i in range(8)]
        audit_cost = [time.process_time()-c0, time.perf_counter()-t0]
        t0, c0 = time.perf_counter(), time.process_time()
        summary = aggregate(rows)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            write(p/"summary.json", summary)
            (p/"report.md").write_text(render(summary, list(range(8))), encoding="utf-8")
        aggregate_cost = [time.process_time()-c0, time.perf_counter()-t0]
        write(OUT/"report-calibration.json", {"archive_reads": 8,
              "audit_cpu_wall_s": audit_cost, "aggregate_output_cpu_wall_s": aggregate_cost})
        return
    seeds = CFG["test"]
    if (OUT/"summary.json").exists() or (OUT/"REPORT.ru.md").exists():
        raise RuntimeError("report already exists")
    summary = aggregate([audit("test", s) for s in seeds])
    write(OUT/"summary.json", summary)
    with (OUT/"REPORT.ru.md").open("x", encoding="utf-8") as f:
        f.write(render(summary, seeds))


if __name__ == "__main__":
    raise SystemExit("Use the bounded supervisor.")
