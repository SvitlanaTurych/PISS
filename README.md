# Лабораторна №3: CI/CD для ML-сервісу (GitHub Actions)

Проєкт = код з ЛР №2 + пайплайн `.github/workflows/ml-pipeline.yml`:
`lint -> train -> verify -> build-push`.

Що змінилося відносно ЛР №2:
- `Dockerfile`: два таргети. `trainer` навчає модель під час `docker run` і пише в змонтований `/artifacts`.
  `runtime` бере модель із каталогу `artifacts/`, а не з етапу збірки.
- `.dockerignore`: рядок `artifacts/` прибрано (`artifacts/` лишається в `.gitignore`).
- `scripts/`: `verify_model.py`, `make_report.py`, `benchmark.py` (з `--out`), `pick_samples.py`.
- замість `ci.yml` - `ml-pipeline.yml`.

Весь пайплайн виконується на серверах GitHub, тому локальний Docker для цієї лаби не обов'язковий.

## Крок 1. Еталонні зразки (локально, потрібен лише Python 3)
    python scripts/pick_samples.py
Скрипт читає архів датасету потоком (~2,3 ГБ трафіку, на диск нічого не зберігається), бере по одному
файлу з ТЕСТОВОЇ вибірки для yes/no/up/down і створює `samples/*.wav` та `samples/expected.json`.
Так зразки гарантовано не входять до навчальної вибірки. Після першого запуску пайплайна, якщо модель
не впізнала якийсь зразок, замініть їх: `python scripts/pick_samples.py --offset 1`.

## Крок 2. Репозиторій
1. Створіть репозиторій на GitHub (public, щоб працював захист гілки на безкоштовному тарифі).
2. Закомітьте весь вміст цієї папки (`samples/*.wav` теж; `artifacts/`, `data/` не комітяться).
3. Гілка за замовчуванням має називатися `main` (інакше замініть назву у workflow).
4. Settings -> Actions -> General -> Workflow permissions: залиште Read; запис пакетів видається
   лише job `build-push` у самому workflow.

## Крок 3. Три запуски
| Тригер | Як запустити | Що відбувається |
|---|---|---|
| pull_request | гілка -> зміна -> Pull Request у main | 2 епохи, перевірка, образ НЕ публікується |
| push у main | merge PR | 10 епох, перевірка, образ у GHCR |
| workflow_dispatch | Actions -> ml-pipeline -> Run workflow (епохи, push_image) | значення з форми |

## Крок 4. Захист гілки
Settings -> Branches -> Add rule для `main` (або Rules -> Rulesets):
- Require a pull request before merging;
- Require status checks to pass: додайте `lint`, `train`, `verify` (з'являться після першого запуску).

## Крок 5. Сценарії для звіту
- Падіння на `verify`: у PR підніміть `MIN_ACCURACY` до 99 або зіпсуйте `samples/expected.json`
  (наприклад, `"yes.wav": "no"`). Зробіть скріншот червоного запуску і заблокованої кнопки Merge.
- Публікація: після push у main перевірте образ (Packages у репозиторії) і локально:
  `docker pull ghcr.io/<owner>/<repo>/kws-api:latest`, запустіть і надішліть запит на `/predict`.
  Пакет за замовчуванням приватний: Package settings -> Change visibility або `docker login ghcr.io`.

## Скріншоти для звіту
Три запуски (PR, push, ручний із формою), список артефактів `model` і `report`, Job Summary,
образ у GHCR, червоний запуск на verify, заблокований PR, правила захисту гілки.

## Таблиця результатів (п. 2.9)
Беріть значення з Job Summary (`report.md`) і тривалість запуску зі сторінки Actions.

| Тригер | Епох | Accuracy, % | Latency mean / p95, мс | Розмір моделі, КБ | Тривалість, хв | Образ опубліковано |
|---|---|---|---|---|---|---|
| pull_request | 2 | | | | | ні |
| push у main | 10 | | | | | так |
| workflow_dispatch | | | | | | |

Test PR
