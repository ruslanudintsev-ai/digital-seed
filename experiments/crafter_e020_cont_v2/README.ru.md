# Crafter E020 · продолжение v2

**PREPARED / scientific continuation NOT_RUN.** Основатель разрешил 10 GiB
суммарно для параллельных игровых экспериментов. Эта версия ограничивает одну
пару supervisor/worker значением 5 GiB (5 368 709 120 байт). Два таких запуска
соответствуют сумме 10 GiB по этому учёту. Координация других процессов и общий
лимит хоста остаются вне supervisor. Измеряется сумма пиков working set двух
процессов с опросом каждые 30 мс. Пики могут быть разновременными, опрос может
пропустить краткий пик. Это watchdog, аппаратный лимит ОС не устанавливается.

Исходный lock продолжения v1 с лимитом 512 MiB сохранён без изменений. Новый
lock связывает его с исходным E020 lock, review, manifest, бюджетом и шестью
снимками. Подготовка читает исходный каталог и восстанавливает жизни в отдельном
локальном каталоге. Научное состояние и журналы остаются вне Git.

Политика, обучение, награды, наблюдения, seed, точки проб и протокол сохранены.
Блок до 5000 действий или одна проба выполняются в свежем процессе. Начальный
накопленный расход 2378,594 из 7200 с сохранён без округления в lock. При сбое
резерв списывается полностью. При превышении RSS кандидат отбрасывается.

## Проверка и подготовка

Из корня репозитория в исходном venv

```powershell
$py = Join-Path $env:TEMP 'digital-seed-crafter-e020-venv/Scripts/python.exe'
$source = Join-Path $env:LOCALAPPDATA 'DigitalSeed/crafter-e020-exploratory'
$root = Join-Path $env:LOCALAPPDATA 'DigitalSeed/crafter-e020-cont-v2'
$review = Join-Path $env:LOCALAPPDATA 'DigitalSeed/reviews/crafter-e020-09c597a4f4e48b5fed775989b7023ba95ed7a93816b8e5b0835a00460682dfa7.json'
& $py -B -m experiments.crafter_e020_cont_v2.runner verify
& $py -B -m unittest experiments.crafter_e020_cont.test_continuation experiments.crafter_e020_cont_v2.test_continuation -v
& $py -B -m experiments.crafter_e020_cont_v2.runner prepare --source $source --review $review --root $root
```

`prepare` требует отсутствующего нового каталога и не выполняет новых действий
в среде. Тесты используют синтетические фикстуры. Проверка лимита использует
искусственный сверхлимитный образец в настоящем watchdog.

## Запуск только после независимого POPPER

`$continuationReview` должен указывать на независимо выданный JSON с полями
`reviewer` = `POPPER`, `decision` = `AUTHORIZE_CONTINUATION`,
`lock_sha256` из `verify`, `original_review` из lock и непустым `evidence`.
Проверка полей не удостоверяет личность автора. До выдачи review научный запуск
запрещён. Повторный запуск требует тот же review и сохраняет накопленный расход.

```powershell
& $py -B -m experiments.crafter_e020_cont_v2.runner run --root $root --review $continuationReview
```

Энергия NOT_MEASURED. Достижение следующей точки в оставшемся бюджете не
гарантировано. Научных выводов эта техническая версия не добавляет.
