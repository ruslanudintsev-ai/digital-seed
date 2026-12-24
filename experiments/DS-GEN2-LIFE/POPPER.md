# POPPER — независимый аудит DS-GEN2-LIFE

**PASS для вывода об отрицательном результате. STOP для интеграции и настройки
этой ветви.** Проверяемая способность — перенос статистики исходов между
контекстами при сохранении A/B. Общий слой не прошёл зарегистрированные
критерии. Независимые таблицы стоит сохранить как научный контроль данного
семейства. Они не продемонстрировали положительного переноса и не являются
новым мозгом.

## Регистрация и причинность

- Проверены 10 хешей v1 по содержимому коммита `4f697ec` и 10 хешей v2
  по рабочим файлам с нормализацией CRLF. `c781635` предшествует
  `7e6a485` в истории Git. В v2 изменены сериализация полей экземпляра
  для размера состояния, выбор манифеста и резерв 10 CPU-с на метод.
  В протокол добавлено описание исправления. Правила прогнозирования,
  параметры, семена и пороги не изменены.
- В `c781635` сохранены частичные результаты dev первой попытки. Для shared,
  independent и global совпали все dev-кривые и пробы; совпал SHA-256
  распакованной dev-трассы. Test-файлов в дереве `c781635` нет. История
  согласуется с регистрацией до test. Отдельного доверенного журнала запуска
  нет, поэтому время фактического исполнения по Git доказать нельзя.
- По `experiment.py` фильтр использует текущие подсказки, предыдущее
  распределение и накопленные исходы. Текущий y поступает после прогноза.
  Таблицы не участвуют в вычислении весов фильтра. Общая таблица даёт
  сглаженный prior из суммы за вычетом локальных мягких счётчиков. В
  независимой руке локальные счётчики сглажены на 0,5. Число контекстов,
  ключи, история и обновление ответственности совпадают.
- Независимо реализованный в памяти фильтр воспроизвёл каждый упакованный
  вектор до и после y, включая пробы, в порядке `run_life`. Сравнение с gzip
  побайтовое. Dev — 61 696 событий, SHA-256
  `e920536b1d3f8fde50d71b9649c04f13b50276d570d9025c3c1a082f4177be61`.
  Test — 246 784, SHA-256
  `006bdfbdb6e96bb0082a6940062ba01d8ef68fe7089ce3b4c0c9553f4d52ff71`.
  Для independent рабочий процесс сравнивал каждый вектор с этой трассой
  и проверял конец файла. Отдельная вторая gzip-копия не сохранялась.
  При воспроизведении использован исходный генератор потоков.
- Проверены все 20 жизней. У связанного C пять отличий от A и четыре от B.
  Независимый C сбалансирован, полные карты dev/test не повторяются,
  независимый C не равен A/B/C. Совпадения по отдельным ключам допустимы.
  У unrelated совпадают x и подсказки истории, длина 2560, исходы задаются
  отдельными картами. На C входы связанного и независимого условий совпадают,
  исходы различаются по картам и независимым шумовым выборкам. Внутри
  условия все методы и режимы получают один поток. Fresh начинает без истории.

## Повторный расчёт

Из сырых `test-*.json` взяты correct/n на C128 для каждой из 16 жизней.
Для каждой пары рассчитана разность, затем 10 000 выборок с возвращением
по 16 жизней, `random.Random(954999)`. Границы — элементы 250 и 9750
отсортированного массива средних с нулевой индексацией. Результаты в п.п.

| Контраст | Среднее [95% CI] |
|---|---:|
| shared warm − fresh | −5,6641 [−6,6406; −4,5898] |
| shared warm − unrelated | +0,9277 [−0,8301; +2,7344] |
| shared − independent, связанный C | −5,3223 [−5,8594; −4,8340] |
| shared warm − fresh, независимый C | −9,5703 [−11,5234; −7,6660] |
| shared − mixture | −0,2930 [−2,4902; +2,0996] |
| independent warm − fresh, связанный C | 0,0000 [−0,8301; +0,8789] |
| independent warm − unrelated, связанный C | +0,5371 [−0,3906; +1,5625] |
| independent warm − fresh, независимый C | −1,3184 [−2,3438; −0,3418] |
| independent − mixture, связанный C | +5,0293 [+2,6367; +7,5684] |

Первые два критерия требуют +3 п.п. и положительной нижней границы,
третий — положительной нижней границы, независимый C допускает −5 п.п.
Все четыре критерия shared провалены. По oriented-пробам падение A после B
и после возврата равно −0,0977 п.п. у обеих рук; остальные средние изменения
A/B после C лежат между −0,0488 и +0,0488 п.п. Удержание проходит допуск.
Static восстанавливает убеждение перед каждым примером, filter обновляет
временное убеждение, oriented предварительно даёт 32 отдельных исхода.
Параметры на пробах заморожены, копии не меняют живую историю. Удержание
подтверждено при этих условиях ориентации, не при мгновенном выборе контекста.

Отдельная реализация таблиц и фильтра воспроизвела все fresh-кривые seed
954100 на пяти префиксах, включая суммы log loss с допуском 1e−9. На новом
seed 955001 первые 128 событий дали shared/independent 117/118 верных на
связанном C и 107/106 на независимом C. Это проверка воспроизведения на
свежем потоке, без изменения порогов и без включения в test-оценку.
Независимый пересчёт трасс и fresh-проверка заняли 1,75 CPU-с, существенно
меньше 120 CPU-с.

## Контроли и цена

На связанном C128 shared даёт 77,54%, 0,963 бита/событие и 0,0693 CPU-с
с историей. Independent даёт 82,86%, 0,865 бита и 0,0479 CPU-с.
LocalMixture даёт 77,83%, 1,029 бита и 0,0469 CPU-с. Контекст включён
в стоимость обеих табличных рук. В зарегистрированную огибающую простых
контролей входят global, flat, decay, mixture, factor. Лучший допустимый
по средней цене — mixture. Выбор на test делает его интервал описательным.
Independent в эту огибающую не входил. Его сравнение с mixture выше
разведочное и не меняет исходные гейты.

Independent достаточно полезен как сохраняемый согласованный контроль:
он дешевле shared в данном измерении и лучше на раннем C, удерживает A/B
и укладывается в допуск независимого C. На C1024 связанного условия
точность 89,03% против 88,35% shared. Однако warm−fresh на C128 равен
нулю в среднем. Фильтр с шестью гипотезами и известными вероятностями
подсказок остаётся существенной предпосылкой. Перенос или открытие факторов
этим контролем не установлены. Его сохранение как baseline не требует
интеграции в ядро.

Измерения CPU короткие и шумные, равенство операций не обеспечено.
Ориентация и пробы входят в процессный бюджет, трассировка исключена из
цены обучения и включена в процессную цену. Заряд неудачного dev — 10 CPU-с
на метод. Максимум по отчётным методам 20,172 CPU-с с зарядом, RSS 88,3 МиБ,
измеренный размер состояния 12 586 байт. Лимиты 300 CPU-с, 512 МиБ RSS и
64 МиБ состояния соблюдены. Размер состояния измерен на контрольных точках,
поэтому это наблюдаемый максимум. Энергия NOT_MEASURED.

Баланс классов независимого C задан, связанный C может быть несбалансирован.
Это ограничивает сравнение семейств, но обе руки внутри каждого условия
видят одинаковые данные. Подсказки и разбиение ключей заданы заранее.
Пассивный прогноз не проверяет активное управление, произвольные среды
или научную новизну. Дефекта контроля, объясняющего провал shared, не найдено.

## Приёмка

`python -B experiments/DS-GEN2-LIFE/test_experiment.py` — 4 PASS.
`python -B experiments/DS-GEN2-LIFE/audit.py` — PASS. Дополнительно
проверены независимый пересчёт, трасса, карты и свежий seed, описанные выше.
Сырые файлы не изменялись. Сохранить negative result и independent как
контроль. **STOP** интеграции и настройки этой ветви. Следующий шаг —
выбор отдельной проверяемой гипотезы по курсу с новой регистрацией.

## Повторение независимой трассы и fresh

Следующий код можно выполнить из корня репозитория через `python -B -`
или сохранить вне репозитория. Он использует генератор потоков проекта,
собственную реализацию фильтра и таблиц, читает результаты без записи.

```python
import copy, gzip, hashlib, itertools, json, math, struct, sys, time
sys.path.insert(0, "experiments/DS-GEN2-LIFE")
import experiment as e

start = time.process_time()
perms = list(itertools.permutations(range(3)))
pack = struct.Struct("<12d")

def norm(v):
    s = sum(v)
    return [x / s for x in v]

class Filter:
    def __init__(self):
        self.b = [1/6] * 6
        self.counts = [[[.5]*3 for _ in range(9)] for _ in range(6)]

    def step(self, event, learn):
        a, b, z1, z2, y = event
        x = 3*a+b
        w = norm([((1-.01)*v+.01/6)*(.8 if p[z1] == z2 else .1)
                  for v, p in zip(self.b, perms)])
        likelihood = [r[x][y]/sum(r[x]) for r in self.counts]
        post = norm([a*b for a, b in zip(w, likelihood)])
        if learn:
            for k, v in enumerate(post):
                self.counts[k][x][y] += v
        self.b = post
        return w, post

def replay(split):
    h, n = hashlib.sha256(), 0
    with gzip.open(e.HERE / (split+"-responsibilities.bin.gz"), "rb") as f:
        def run(m, seq, learn, static=False):
            nonlocal n
            for event in seq:
                b = m.b[:]
                w, p = m.step(event, learn)
                if static:
                    m.b = b
                raw = pack.pack(*(w+p))
                assert f.read(96) == raw, (split, n)
                h.update(raw)
                n += 1
            assert time.process_time()-start < 110

        def probes(m, s):
            for phase in (0, 1):
                orient = e.life.stream(s, phase, 32, 810000+phase)
                test = e.life.stream(s, phase, 128, 820000+phase)
                for mode in ("static", "filter", "oriented"):
                    c = copy.deepcopy(m)
                    if mode == "oriented":
                        run(c, orient, False)
                    run(c, test, False, mode == "static")

        worlds = e.worlds()
        for seed in e.CFG[split+"_seeds"]:
            world = worlds[seed]
            seq, other, ci = e.streams(seed, world)
            s, m = world[0], Filter()
            for block in seq[:3]:
                run(m, block, True)
                probes(m, s)
            u, fresh = Filter(), Filter()
            run(u, sum(other, []), True)
            for target in (seq[3], ci):
                for mode, base in (("warm", m), ("fresh", fresh), ("unrelated", u)):
                    c = copy.deepcopy(base)
                    run(c, target, True)
                    if mode == "warm":
                        probes(c, s)
        assert f.read(1) == b""
    print(split, n, h.hexdigest())

def fresh_scores(seed, world, recorded=False):
    seq, _, ci = e.streams(seed, world)
    for condition, target in (("related", seq[3]), ("independent", ci)):
        states = [Filter(), Filter()]
        local = [[[[0.]*3 for _ in range(9)] for _ in range(6)] for _ in range(2)]
        base, scores = [[0.]*3 for _ in range(9)], [[], []]
        for event in target:
            a, b, z1, z2, y = event
            x = 3*a+b
            for i, m in enumerate(states):
                w = norm([((1-.01)*v+.01/6)*(.8 if p[z1] == z2 else .1)
                          for v, p in zip(m.b, perms)])
                rows = []
                for k in range(6):
                    r = local[i][k][x]
                    if i == 0:
                        prior = norm([max(0., base[x][j]-r[j])+.5 for j in range(3)])
                        rows.append(norm([r[j]+3.*prior[j] for j in range(3)]))
                    else:
                        rows.append(norm([v+.5 for v in r]))
                pred = [sum(w[k]*rows[k][j] for k in range(6)) for j in range(3)]
                scores[i].append((int(max(range(3), key=pred.__getitem__)==y),
                                  -math.log2(pred[y])))
                ww, post = m.step(event, True)
                assert ww == w
                for k, v in enumerate(post):
                    local[i][k][x][y] += v
            base[x][y] += 1
        for i, name in enumerate(("shared", "independent")):
            vals = {n: (sum(v[0] for v in scores[i][:n]),
                        sum(v[1] for v in scores[i][:n])) for n in e.CFG["points"]}
            if recorded:
                raw = json.loads((e.HERE/("test-"+name+".json")).read_text(encoding="utf8"))
                row = next(r for r in raw["rows"] if r["seed"] == seed)
                for n, (correct, bits) in vals.items():
                    ref = row["results"][condition]["fresh"]["curve"][str(n)]
                    assert correct == ref["correct"] and abs(bits-ref["bits_sum"]) < 1e-9
            print(seed, condition, name, "C128", vals[128])

for split in ("dev", "test"):
    replay(split)
worlds = e.worlds()
seed = e.CFG["test_seeds"][0]
fresh_scores(seed, worlds[seed], True)
seed = 955001
maps, _ = e.life.world(seed)
import random
r = random.Random(seed+7000000)
ind = list(range(3))*3
r.shuffle(ind)
other = []
for _ in range(2):
    v = list(range(3))*3
    r.shuffle(v)
    other.append(v)
fresh_scores(seed, (seed, maps, ind, other))
print("CPU seconds", time.process_time()-start)
```
