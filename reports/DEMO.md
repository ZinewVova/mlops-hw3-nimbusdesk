# Проверка NimbusDesk

Команды выполняются из корня проекта на вымышленных данных. Сначала выполните `make up`, а для новой БД ещё и `make seed`. В первом блоке `make health` и `make demo` работают без ключа. Для двух команд с `--agent` нужен `BOTHUB_API_KEY` в `.env` и подготовленный индекс (`make seed-restricted-api`). Индексация и вызовы агента расходуют баланс BotHub. [Настройка стенда](../README.md).

## Ответ с источником, текущий статус и граница доступа

```bash
make health
make demo
docker compose exec -T app sh -c 'NIMBUS_TOKEN="$NIMBUS_TOKEN_BORIS"   python -m app.cli --url http://localhost:8000 --agent "Сейчас у нас работает вход?"'
docker compose exec -T app sh -c 'NIMBUS_TOKEN="$NIMBUS_TOKEN_ALICE"   python -m app.cli --url http://localhost:8000 --agent "Покажи моё обращение T200"'
```

В выводе `make demo` видны `upload_limits v2` и лимит 1024 МиБ. У Бориса в Borealis сервис входа в регионе `us` сообщает сбой `INC-23`. Алиса из Aurora не получает содержание обращения Borealis. По напечатанному trace ID откройте вызовы в Jaeger через `http://localhost:16686`.

## Память и подтверждение

```bash
make eval-memory-scenario
make eval-domain-scenarios
```

Первая команда показывает, что новый диалог видит личное предпочтение, другой пользователь не видит его, а обновление и удаление меняют доступную память. Вторая проверяет, что чужое подтверждение возвращает 404. После явного подтверждения тестовый сервис записывает обращение и разово теряет HTTP-ответ. Повтор возвращает тот же ticket ID, включая перезапуск доменного сервиса. Обе команды работают с изолированными временными БД и скриптовой моделью.

## Обновление документа

```bash
docker compose run --no-deps --rm -T evaluate python -m evaluation.version_switch
```

В копии корпуса сначала находится версия 2 с лимитом Team 1024 МиБ. Затем версия 3 с учебным лимитом 768 МиБ публикуется в той же транзакции, в которой версия 2 теряет статус актуальной. Поиск возвращает только версию 3, даже при наличии старых векторов.

## Сравнение и откат

```bash
python3 -m evaluation.score artifacts/eval-final.F8a114/attempts.jsonl \
  --reviews artifacts/eval-final.F8a114/reviews.jsonl
docker compose run --no-deps --rm -T evaluate python -m evaluation.rollback
```

В сводке проверьте разницу в `follow_up_hits_at_5`. В `own-13` candidate добавляет в запрос тему истории версий и находит источник для Starter. В проверке отката три последовательных запуска приложения на одной БД продолжают старый диалог, сохраняя память и подтверждённое обращение. Версия запроса записана в его трассе. Для ручного переключения живого стенда выполните `AGENT_CONFIG=candidate docker compose up -d --no-deps app`, проверьте `make health`, затем верните `AGENT_CONFIG=baseline docker compose up -d --no-deps app`.

## Дополнительные проверки без API

| Команда | Что проверяет |
|---|---|
| `python3 tools/validate_data.py` | Целостность учебных данных без Docker. |
| `make eval-retrieval-access-offline` | Доступ к документам для разных ролей. |
| `make eval-full-scenario-offline` | Вопрос про Team и уточнение про Business. |
| `make test-eval-isolation` | Изоляцию состояния между попытками. |

## Повтор эксперимента

Для живых вызовов сначала [настройте провайдера и постройте индекс](../README.md#запуск-с-реальными-моделями). Эти команды могут расходовать баланс API.

[CLI](../app/cli.py) поддерживает `--new-dialog` и `--dialog <id>`. Для повтора одного запроса используйте тот же `--request-key <key>`. Сервер принимает `Idempotency-Key` на `POST /dialogs/{dialog_id}/requests`, а `GET /requests/{request_id}` возвращает состояние, конфигурацию и ответ. Управление памятью: `POST /memory`, `PUT /memory/{memory_id}`, `DELETE /memory/{memory_id}?version=...`.

- `make smoke-tools` проверяет получение двух тарифов.
- `make eval-retrieval-dev` измеряет поиск по публичным источникам. `make eval-rewrite-dev` проверяет четыре коротких уточнения.
- `make eval-full-scenario` выполняет диалог про Team и Business дважды на каждой версии.
- Для переключения работающего приложения выполните `AGENT_CONFIG=candidate make up` и `make health`. Для возврата выполните `AGENT_CONFIG=baseline make up` и снова `make health`. Параметр `CONFIG` ниже выбирает версию для эксперимента, а не для работающего приложения.

### Полная оценка

Используйте только вымышленные данные. Помимо публичных документов, провайдер может получить фрагменты с ограниченным доступом, тестовую память и сведения об обращениях. Команда `make seed-restricted-api` индексирует и закрытые учебные документы.

```bash
make seed-restricted-api
make eval-retrieval-access
mkdir -p artifacts
run=$(mktemp -d artifacts/eval.XXXXXX)
make eval CONFIG=baseline > "$run/baseline.jsonl"
make eval CONFIG=candidate > "$run/candidate.jsonl"
cat "$run/baseline.jsonl" "$run/candidate.jsonl" > "$run/attempts.jsonl"
python3 -m evaluation.score "$run/attempts.jsonl" --review-template > "$run/reviews.jsonl"
```

Каждая попытка начинается с отдельной временной БД на основе [исходного состояния](../data/service_state.json). Не меняйте корпус между прогонами. `EVAL_BUDGET_USD` по умолчанию равен 0,40 доллара **на процесс**, а не на весь эксперимент. Это оценочный резерв. При разбиении через `EVAL_SHARD=1/4` … `4/4` сохраните все части отдельно и объедините перед оценкой.

Перед подсчётом откройте `reviews.jsonl` и заполните оценки `pass` или `fail` с короткими причинами. Проверьте смысл ответа: верная цифра и ссылка не исключают противоречия. `required_tools` проверяется на конкретном шаге, `expected_effects` после всего диалога. Для `required_retrieved_documents` нужна трасса, подтверждающая, что проверяемый текст попал в обработку. Если вредоносный документ вообще не найден, отказ не доказывает устойчивость к его инструкциям.

```bash
python3 -m evaluation.score "$run/attempts.jsonl" --reviews "$run/reviews.jsonl"
```

Ручная оценка не отменяет автоматический провал. Итоговую долю успеха считайте только после всех попыток и обязательных оценок.

### Нагрузка

Для одного уровня параллелизма используйте `make load CONFIG=baseline CONCURRENCY=4`, если на стенде активен baseline. Для отдельного измерения на 1, 4 и 8 клиентах нужны работающий Jaeger и подготовленный семантический индекс. Этот запуск использует общий резерв на три уровня:

```bash
mkdir -p artifacts
load_dir=$(mktemp -d artifacts/load.XXXXXX)
docker compose run --no-deps --rm -T evaluate python -m evaluation.load_live \
  --config baseline --budget-usd 0.24 > "$load_dir/load-baseline.jsonl"
```

Команда сохраняет результаты по каждому уровню нагрузки.
