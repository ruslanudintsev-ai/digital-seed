# DS-B001: сводка наблюдений для будущей связи с авторами

23.12.2026, 11:46 ЕКБ. **Ничего нового не отправлять до отдельного решения Руслана.** Это рабочий список, а не обвинение в ошибках научной статьи. Два разных источника и группы авторов не смешивать.

## A. Wilbers et al., Science Advances (2023)
Статья https://doi.org/10.1126/sciadv.ade3300; архив https://doi.org/10.34894/L5J0SD v3.0. Источники и SHA-1 записаны в журнале DS-B001. NEURON 8.2.7, не использованная в статье версия 7.8.

| ID | Наблюдение | Статус / доказательство | Влияние / вопрос |
|---|---|---|---|
| W1 | В trap0 проверяется сумма v+th вместо разности v-th; некорректная ветвь около противоположного порога. | Подтверждено в скомпилированном оригинальном Na/K MOD, [329c5e9](https://github.com/ruslanudintsev-ai/digital-seed/commit/329c5e9); математическое исправление 8/8 [38da763](https://github.com/ruslanudintsev-ai/digital-seed/commit/38da763). Уже сообщено автору 23.12. | В проверенных пяти AP исправление результата не изменило. Влияние на выводы статьи не установлено. Не дублировать сообщение. |
| W2 | В explore2d_accommodation порог рассчитывается раньше обновления gbar. | Независимо воспроизведено с четырьмя исходными MOD: 10/14 отличий порога; 28 траекторий, все 5 AP. При правильном порядке результаты не зависят от обхода. [057d020](https://github.com/ruslanudintsev-ai/digital-seed/commit/057d020). | Максимально 1.329 п.п. подъёма и 1.612 п.п. спада. Пока семь узлов, bounded 1pA вместо оригинального поиска; 20x20 сетка и публикация не проверены. Проверить полностью до письма. |
| W3 | apclamp_na.py использует H_wide.csv, а сравнение amps_na.csv численно соответствует Hnarrow из workbook. | Подтверждено сопоставлением таблиц на AP2/5/20/200 и чтением исходника. [7fcda50](https://github.com/ruslanudintsev-ai/digital-seed/commit/7fcda50). | Может быть намеренная методика. Попросить подтвердить происхождение H_wide и Hnarrow и соответствие Fig.5. Не утверждать дефект. |
| W4 | Модель K/AP нормируется на максимум (часто AP2), эксперимент — на AP1. | Исходник и численное воспроизведение [05cb238](https://github.com/ruslanudintsev-ai/digital-seed/commit/05cb238). | Авторы отмечают меньшую точность K-модели; разные знаменатели затрудняют прямое сопоставление. Не считать новым физиологическим открытием. |
| W5 | В Fig.3 скрипт ожидает exclude, которого нет в доступном workbook. | Архивный plots_fig3.py и data_fig3.xlsx проверены; [журнал](AGGREGATION.md). | Попросить исходные исключения/QC, не угадывать флаги. |
| W6 | Восстановление K: биологическая серия 200 квадратных импульсов, архивный fit использует 5-секундный прямоугольный стимул. | Нативная симуляция [a985f24](https://github.com/ruslanudintsev-ai/digital-seed/commit/a985f24), чувствительность [9a0e3ad](https://github.com/ruslanudintsev-ai/digital-seed/commit/9a0e3ad), границы [9e4f2ac](https://github.com/ruslanudintsev-ai/digital-seed/commit/9e4f2ac) и нормировка [23e72be](https://github.com/ruslanudintsev-ai/digital-seed/commit/23e72be). | Попросить режим, длительность импульсов, интервалы, удерживающий потенциал, нормировку и порядок предъявления. Модель может объяснять часть дефицита при различном исходном/восстановительном состоянии. Нельзя считать доказательством дополнительного состояния. |
| W7 | Длительный 200-AP clamp: Na и K модель сохраняет больше тока, чем эксперимент. | [Na](https://github.com/ruslanudintsev-ai/digital-seed/commit/7fcda50) AP200 89.33% vs Hwide 73.27%, [K](https://github.com/ruslanudintsev-ai/digital-seed/commit/c43498d) 67.48% vs 42.75%. | Расширение авторской 5-AP симуляции. Ограничение модели, не ошибка статьи. Отдельно указать условия и не распространять на весь мозг. |

### Предварительная формулировка для будущего письма (не отправлено)
Dear authors, following our earlier numerical note, we found an order-dependence in explore2d_accommodation: the stimulus threshold is evaluated before updating the interpolated conductances. A small independent NEURON reproduction with the published four MODs demonstrates different thresholds depending on traversal order; assigning the new conductances first removes this dependence. We are checking the full original grid and do not yet claim an effect on the published conclusions.

We also have questions about waveform provenance (H_wide command and Hnarrow-associated comparison CSV), the recovery pulse protocol and reference normalization, and the missing exclusion field in the Figure 3 workbook. We will share concise reproduction scripts and results once the checks are complete.

## B. Barzo et al. / DANDI 001281 — другая группа
https://doi.org/10.7554/eLife.100390.3 ; DANDI release 0.251110.1752.

- B1: response CurrentClampSeries declares V, conversion=1e-12, offset=0; raw pilot baselines near -0.07, description Vm (Volt). 457 files checksum verified, donor-aware development/holdout split retained. Author queried already; pending clarification. **Do not send repeated inquiry or reinterpret units as confirmed.**
- B2: missing recording-quality information (series resistance, holding current, protocol/feature definition) needs clarification; no imputation or holdout access. See [journal](AGGREGATION.md) and [cohort report](COHORT-FULL-PROVISIONAL.md).

## Stop conditions
No more letters before explicit approval. Record substantive findings here, separating confirmed reproducibility defect, unresolved metadata questions, and model limitations. Do not use arbitrary model additions to reproduce a desired result. Retain original data, exact source versions, raw outputs and independent comparisons. 