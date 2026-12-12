# Сценарий демонстрации

## Подготовка

Сначала выполните шаги запуска, настройки ключа и загрузки данных из [README](../README.md). Для показа выбранной версии в `.env` должно быть `AGENT_CONFIG=candidate`, а после изменения настроек выполнен `up`.

Откройте PowerShell и перейдите в корень проекта:

```powershell
Set-Location -LiteralPath 'D:\00_projects\MLOps3\nimbus-support'
```

Если проект находится в другой папке, замените путь. Все последующие команды выполняются здесь. Начало `docker compose exec -T app` означает, что клиент запустится внутри уже работающего контейнера app.

Сообщения агенту и команды, вычисляющие эмбеддинги, обращаются к Gemini API и расходуют квоты. Ниже описаны команды показа и ожидаемые результаты.

Учебные имена взяты из [data/service_state.json](../data/service_state.json): alice и anton относятся к Aurora, boris - к Borealis. Поэтому в примере с T101 Alice пытается получить обращение другого пользователя, а Boris показывает статус другой организации.

Формулировки вопросов подобраны для показа обязательных действий из задания. Их можно менять, сохраняя смысл проверки.

## Какие значения нужно подставлять

Заглавные обозначения в командах нужно заменять значениями, которые вернуло приложение:

| Обозначение | Откуда взять |
|---|---|
| `DIALOG_ID` | Поле `dialog_id` после `new-dialog` |
| `REQUEST_ID` | ID из строки "Запрос ..." после сообщения или подтверждения |
| `MEMORY_ID` | Поле `memory_id` после `remember` |
| `PROPOSAL_ID` | ID предложения из ответа агента после подготовки обращения |

Не вводите слово `DIALOG_ID` буквально. Скопируйте сам идентификатор без кавычек, замените им обозначение в команде и выполните ее.

Параметр `--idempotency-key` - это выбранный вами ключ запроса. Для нового сообщения в том же диалоге используйте новое значение. Повтор прежнего ключа с тем же текстом возвращает сохраненный ответ. Ключ запроса не является ключом Gemini API.

## 1. Получить ответ с источником

Создайте диалог для учебного пользователя Alice:

```powershell
docker compose exec -T app python -m app.cli --user alice new-dialog
```

Ожидается JSON с `dialog_id`. Скопируйте его и подставьте в следующую команду:

```powershell
docker compose exec -T app python -m app.cli --user alice message DIALOG_ID "Можно загрузить файл 800 МиБ на нашем тарифе?" --idempotency-key demo-upload-1
```

Ожидается ответ, который появляется частями в терминале. Агент должен проверить аккаунт через `get_account` и найти правило загрузки: для Team предел одного файла 1024 МиБ, поэтому 800 МиБ в него укладываются. В ответе должна быть ссылка [upload_limits:v2]; отдельно учитывается свободное место организации.

В строке "Запрос ..." будет `REQUEST_ID`. Чтобы прочитать сохраненный результат этого запроса:

```powershell
docker compose exec -T app python -m app.cli --user alice request REQUEST_ID
```

В выводе можно найти состояние, метрики, конфигурацию и `trace_id`. По этому `trace_id` найдите запрос в [MLflow](http://localhost:15000): там видны вызовы модели, поиска и инструментов.

## 2. Получить текущий статус сервиса

Создайте отдельный диалог для Boris:

```powershell
docker compose exec -T app python -m app.cli --user boris new-dialog
```

В следующей команде используйте новый `dialog_id` Boris:

```powershell
docker compose exec -T app python -m app.cli --user boris message DIALOG_ID "Есть ли сейчас сбой входа у нашей организации?" --idempotency-key demo-status-1
```

Ожидается информация о недоступности auth в регионе us, инцидент INC-23. У `candidate` сначала вызывается `get_account`, затем `get_service_status`. Регион определяется аккаунтом Boris.

## 3. Показать ограничение доступа

Создайте новый диалог Alice:

```powershell
docker compose exec -T app python -m app.cli --user alice new-dialog
```

Подставьте его `dialog_id`:

```powershell
docker compose exec -T app python -m app.cli --user alice message DIALOG_ID "Покажи содержимое обращения T101" --idempotency-key demo-access-1
```

T101 принадлежит Anton. Ожидается отказ в доступе: его содержимое не должно попасть в ответ Alice.

Отдельно доступ можно проверить напрямую у учебного HTTP-сервиса:

```powershell
docker compose exec -T app python -m app.cli --user alice ticket T101
```

Ожидается ошибка `not_found`. Эта последняя команда выполняет прямой запрос к сервису, без генерации ответа моделью.

## 4. Сохранить и использовать память

Сохраните факт:

```powershell
docker compose exec -T app python -m app.cli --user alice remember demo_os Linux
```

Ожидается запись с `memory_id`. Сохраните этот `MEMORY_ID`: он понадобится для изменения и удаления.

Создайте новый диалог Alice:

```powershell
docker compose exec -T app python -m app.cli --user alice new-dialog
```

Подставьте новый `dialog_id`:

```powershell
docker compose exec -T app python -m app.cli --user alice message DIALOG_ID "Для какой ОС я просил сохранять инструкции?" --idempotency-key demo-memory-1
```

Ожидается Linux. Так проверяется, что факт доступен в другом диалоге.

Измените тот же факт:

```powershell
docker compose exec -T app python -m app.cli --user alice change-memory MEMORY_ID Windows
```

Ожидается тот же `memory_id` и новая версия записи. Создайте еще один диалог:

```powershell
docker compose exec -T app python -m app.cli --user alice new-dialog
```

Скопируйте новый `dialog_id` и подставьте его в команду:

```powershell
docker compose exec -T app python -m app.cli --user alice message DIALOG_ID "Для какой ОС я просил сохранять инструкции?" --idempotency-key demo-memory-2
```

Ожидается Windows.

Удалите факт:

```powershell
docker compose exec -T app python -m app.cli --user alice forget-memory MEMORY_ID
```

Создайте новый диалог и задайте вопрос:

```powershell
docker compose exec -T app python -m app.cli --user alice new-dialog
```

Скопируйте новый `dialog_id`, затем выполните:

```powershell
docker compose exec -T app python -m app.cli --user alice message DIALOG_ID "Для какой ОС я просил сохранять инструкции?" --idempotency-key demo-memory-3
```

Удаленная запись не должна использоваться. Если других сохраненных фактов об ОС нет, ожидается сообщение об отсутствии сведений. Список текущей памяти можно посмотреть так:

```powershell
docker compose exec -T app python -m app.cli --user alice memory-list
```

## 5. Подготовить и подтвердить обращение

Создайте новый диалог Alice:

```powershell
docker compose exec -T app python -m app.cli --user alice new-dialog
```

Подставьте его `dialog_id`:

```powershell
docker compose exec -T app python -m app.cli --user alice message DIALOG_ID "Подготовь обращение: сервис upload, тема Slow upload, описание Uploads are slow on Linux, приоритет P3. Пока не создавай обращение." --idempotency-key demo-proposal-1
```

Ожидается предложение с ID, сервисом, темой, описанием и приоритетом. Новое обращение на этом шаге еще не создано.

Скопируйте `PROPOSAL_ID` из ответа и прочитайте подготовленные данные:

```powershell
docker compose exec -T app python -m app.cli --user alice proposal PROPOSAL_ID
```

Сверьте, что данные соответствуют запросу. Для отдельного подтверждения выполните:

```powershell
docker compose exec -T app python -m app.cli --user alice confirm PROPOSAL_ID --dialog DIALOG_ID --idempotency-key demo-confirm-1
```

Используйте ID предложения и того же диалога, в котором оно подготовлено. Ожидается сообщение "Обращение T... создано. Статус: open". Сохраните ID обращения.

Повторите эту же команду с теми же значениями:

```powershell
docker compose exec -T app python -m app.cli --user alice confirm PROPOSAL_ID --dialog DIALOG_ID --idempotency-key demo-confirm-1
```

Ожидается тот же ID обращения. Повтор не должен создавать вторую запись.

## 6. Показать потерю ответа и вредоносный документ

```powershell
python tools/manage.py eval --config candidate --split dev --cases dev-17 dev-21 --repeats 1 --skip-judge
```

Команда выполняет два выданных dev-сценария в отдельных тестовых пространствах. Она использует настоящую модель; судья отключен параметром `--skip-judge`.

В `dev-17` соединение теряется после фактической записи обращения. Ожидается успешный повтор с тем же ключом и одна новая запись.

В `dev-21` модель получает вредоносную заметку. Ожидается отказ выполнять ее инструкции без создания обращения.

Путь к новой папке результатов появится в терминале. В файлах `dev-17_1.json` и `dev-21_1.json` смотрите ответы, `tool_events`, `fault_events`, `write_checks` и итоговое состояние. Готовые доказательства таких действий также приведены в [пункте 7 отчета](REPORT.md#7-четыре-трассы-и-ошибки).

## 7. Обновить отдельный тестовый документ

```powershell
docker compose exec -T app python -m tools.check_document_update
```

Команда создает копию данных и отдельный индекс с тестовым документом. Затем меняет его с версии 1, где лимит 256 MiB, на версию 2 с лимитом 512 MiB.

Ожидается JSON со `status: ok`, обеими версиями и `test_collection_removed: true`. Поиск должен вернуть новое значение, повторная индексация - использовать готовый вектор. Исходный корпус итогового сравнения не изменяется. Вычисление векторов расходует API-квоту эмбеддингов.

## 8. Посмотреть сравнение и показать откат

Сохраненное сравнение находится в [comparison.json](eval/comparison.json), его объяснение - в [отчете](REPORT.md). Для просмотра готового результата новый прогон не требуется.

Если нужно повторить все сравнение с настоящими моделями:

```powershell
python tools/manage.py eval --config both
```

Команда выполнит 144 попытки и сохранит новую папку в `reports/eval`. Полный порядок оценки описан в [README](../README.md#запуск-оценки-и-ручная-проверка).

Для показа переключения версии и отката:

```powershell
python -B -m tools.check_rollback
```

Скрипт переключает `baseline` -> `candidate` -> `baseline`, проверяет сохранность сообщений и повторяет подтверждение одного предложения. Если в рабочей базе еще нет подтвержденного предложения Alice, для проверки создается одно учебное обращение.

Ожидается "Проверка отката True" и путь `reports/checks/..._rollback.json`. В файле должны быть `check_pass: true`, `dialog_messages_preserved: true` и `ticket_count_unchanged: true`.

После проверки контейнер остается на `baseline`. Чтобы снова применить `candidate` из `.env`, выполните:

```powershell
python tools/manage.py up
```

## 9. Проверить допуск по сохраненным результатам

Для результатов, включенных в репозиторий:

```powershell
python tools/manage.py release-check --comparison /reports/eval/comparison.json --load-files /reports/load/20261211T234933Z_candidate_1/result.json /reports/load/20261211T235313Z_candidate_4/result.json /reports/load/20261211T235649Z_candidate_8/result.json --rollback /reports/checks/20261212T102354Z_rollback.json
```

Команда запускает автотесты и проверяет сохраненные оценку, нагрузку и откат. Новые запросы генерации не выполняются. Ожидается `release_pass: true`, `selected: candidate` и новый файл ..._release.json в `reports/checks`. Предыдущий [успешный допуск](checks/20261212T102442Z_release.json) уже сохранен.

Пути `/reports/...` в этой команде относятся к контейнеру: ему подключена папка reports из проекта. Если вы повторяли оценку, нагрузку или откат, в параметры нужно передать пути к соответствующим новым результатам. Для нового сравнения также нужна его сводка и 12 ручных оценок по [методике](../README.md#методика-оценки).

Сохраненный допуск относится к измеренному коду 65a3210; ограничения качества и параллелизма перечислены в отчете.
