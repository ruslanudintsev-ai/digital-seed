"""Render a reproducible report from completed, frozen results, no new simulation."""
from pathlib import Path
import json,sys,statistics,hashlib
from collections import Counter
r=Path(sys.argv[1]);a=json.loads((r/'results.json').read_text(encoding='utf8'));o=Path(sys.argv[2]);o.mkdir(parents=True,exist_ok=True)
for n in ('LOCK.json','manifest.json','results.json'):
 (o/n).write_bytes((r/n).read_bytes())
paths=sorted(r.glob('traces/*.npz'));(o/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  traces/{p.name}\n' for p in paths),encoding='utf8')
M=a['models'];h=a['h1'];F=a['failures'];cfg=json.loads((r/'LOCK.json').read_text(encoding='utf8'))
def f(v):return '—' if v is None else f'{v:.6f}'
L=['# DS-E001 — сравнение одиночных нейронов','',f"**Итог H1: {'поддержана' if h['supported'] else 'не поддержана'}**. Критерий зарегистрирован до начала, не изменялся после получения данных.",'',f"Код: `{a['manifest']['commit']}`. SHA-256 конфигурации: `{a['manifest']['lock_sha256']}`. CPU, Python {a['manifest']['python']}, NumPy {a['manifest']['numpy']}, SciPy {a['manifest']['scipy']}. Общий wall-clock {a['wall_seconds']:.1f} с. Одиночные клетки, без синапсов и обучения.",'','## Калибровка','','| Модель | Порог | Единицы | Амплитуда S2 |','|---|---:|---|---:|']
for k,v in M.items():L.append(f"| {k} | {v.get('rheobase')} | {cfg['models'][k]['unit']} | {v.get('paired_pulse_amp') if v.get('paired_pulse_amp') is not None else 'NOT CALIBRATED'} |")
L+=['','Первая возрастающая точка с ≥3 спайками в последние 500 мс ступени 1000 мс. Это конечновременный порог, не универсальный реобазис. Сравнение относительно индивидуального порога, не одинаковых физических токов.','','## H1: адаптация','','| I / Iₚ | LIF: спайки | LIF: A | RS: спайки | RS: A | H1 |','|---:|---:|---:|---:|---:|---|']
for x in h['conditions']:L.append(f"| {x['relative']:g} | {x['lif_spikes']} | {f(x['lif_A'])} | {x['rs_spikes']} | {f(x['rs_A'])} | {'PASS' if x['pass'] else 'нет'} |")
L+=['',f"Максимум соседних амплитуд, выполнивших критерий: {h['max_adjacent']} (требуется 2). A = отношение медиан последних и первых трёх непересекающихся ISI; минимум семь спайков. При нехватке спайков A неопределено, не ноль.",'','### Описательное наблюдение RS','','| I / Iₚ | Первый ISI, мс | Второй | Третий |','|---:|---:|---:|---:|']
for x in M['izh_rs'].get('s1',[]):
 ev=[t for t in x['level'][-1]['spikes'] if 0<=t<1000-1e-7];isi=[v-u for u,v in zip(ev,ev[1:])]
 if len(isi)>=3:L.append(f"| {x['relative']:g} | {isi[0]:.3f} | {isi[1]:.3f} | {isi[2]:.3f} |")
L+=['','У RS ранний интервал короче последующих, но медиана первых трёх может сгладить переходный процесс. Это не доказательство отсутствия известной адаптации модели и не свидетельство обучения. Новый анализ первого интервала потребует отдельной гипотезы; не заменяет H1.','','![H1](DS-E001-H1.png)','','## Динамика и сходимость','','| Модель | I / Iₚ | Спайки | A | Начальная пачка | Сходимость двух тонких шагов |','|---|---:|---:|---:|---|---|']
for k,v in M.items():
 for x in v.get('s1',[]):
  m=x['level'][-1]['metrics'];p=x['fine_pair'];L.append(f"| {k} | {x['relative']:g} | {m['count']} | {f(m['adaptation'])} | {'да' if m['initial_burst'] else 'нет'} | {'PASS' if p['pass'] else 'FAIL'} |")
L+=['','![Траектории](DS-E001-voltages.png)','',f"Записано отказов/несходимостей: {len(F)}. Категории: {dict(Counter(v.get('stage',v.get('status','UNKNOWN')) for v in F))}. Полная запись в results.json → failures.",'','H2: начальная пачка — два ISI ≤10 мс и последующий интервал/пауза ≥20 мс; описательное наблюдение без поправки на множественные проверки. H3: подготовительный тест HH против DOP853 на 20 мс включал спайк и RMS; тот же RHS не является независимым биологическим эталоном. Полной проверки ширины спайков и порядка токов на длинном независимом ряду нет. HH — модель аксона кальмара.','','## Вычисления (описательная H4)','','| Модель | dt 0,01 мс: wall, с | Тонкий dt: wall, с | CPU, с (тонкий) | RSS после, MiB |','|---|---:|---:|---:|---:|']
for k,v in M.items():
 b=v.get('benchmark',{});c=b.get('common_dt',[]);d=b.get('validated_fine',[])
 if c and d:L.append(f"| {k} | {statistics.median(x['wall_s'] for x in c):.3f} | {statistics.median(x['wall_s'] for x in d):.3f} | {statistics.median(x['cpu_s'] for x in d):.3f} | {statistics.median(x['rss_bytes'] for x in d)/1024**2:.1f} |")
L+=['','Медианы 5 замеров после 2 прогревов, без сохранения траекторий. RSS конечный, не пиковый, не изолированная стоимость модели. H4 не подтверждена формальным парным интервалом. Энергия не измерялась, GPU не использован. Общий dt не доказывает равную точность.','','## Однопараметрическая чувствительность','','| Модель | OK / выполнено | Спайки: min–max | A: min–max (определённые) |','|---|---:|---|---|']
for k,v in M.items():
 rob=v.get('robustness',[]);ok=[x for x in rob if x['status']=='OK'];vals=[x['metric']['adaptation'] for x in ok if x['metric']['adaptation'] is not None];counts=[x['metric']['count'] for x in ok]
 L.append(f"| {k} | {len(ok)}/{len(rob)} | {min(counts) if counts else '—'}–{max(counts) if counts else '—'} | {f(min(vals)) if vals else '—'}–{f(max(vals)) if vals else '—'} |")
L+=['','H5 NOT RUN: нет заранее отобранного физиологического ряда. H6: однофакторные вариации на 1,25× номинальном пороге, без перекалибровки; многопараметрический holdout NOT RUN. H6 не подтверждена. Нативный физический sweep не проведён. S5 seed 1001–1010.','','## Данные и воспроизведение','',f"Калибровок: {len(a['calibration'])}; S1: {len(a['s1'])}; S0–S5 и вариации: {len(a['aux'])}. Исходные {len(paths)} NPZ ({sum(p.stat().st_size for p in paths)/1024**2:.1f} MiB) сохранены локально без перезаписи. SHA-256 каждого в RAW-SHA256.txt; полные метрики, манифест и конфигурация включены в Git. Большие траектории не включены; повторение возможно из чистого checkout исходного коммита.",'','```sh','python -m unittest discover -s tests -v','python -m digital_seed.official_e001','```','','Версии зависимостей в manifest.json. Повторный запуск в новом чистом checkout; не перезаписывать оригинал. Графики: `python scripts/plot_e001.py <run-dir> <output-dir>` (Pillow). SHA проверяет сохранность файлов, не требует совпадения ZIP-метаданных/времени выполнения. Ручная лаборатория отдельна.','','**Следующая стадия DS-E002 только после рассмотрения результатов; никаких выводов об интеллекте, памяти или обучении.**']
(o/'REPORT.ru.md').write_text('\n'.join(L)+'\n',encoding='utf8')
print('traces',len(paths),'failures',len(F),'H1',h['supported'])
