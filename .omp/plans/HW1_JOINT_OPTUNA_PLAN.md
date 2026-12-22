# HW 1: совместный Optuna-поиск архитектуры и гиперпараметров в пункте 6

## Context

В `hw_1/hw_1.ipynb` пункт 6 сейчас подбирает факторы последовательно: гиперпараметры при фиксированной архитектуре, затем порядок `BatchNorm1d`/`Dropout`, затем ширины слоёв и `p`. Из-за этого поздние решения оцениваются при гиперпараметрах, выбранных для другой сети. Нужно заменить эту цепочку одним Optuna-поиском, который одновременно перебирает архитектуру (число и ширину скрытых слоёв), расположение `BatchNorm1d`/`Dropout`, активацию, `p`, `lr` и `batch_size`, а затем вокруг лучшей конфигурации провести контрольное сравнение расположения BN/Dropout и `p`. Пункты 1–5 (данные, бейзлайн, циклы обучения, тест бейзлайна) не меняются.

## Approach

### 1. Обобщить улучшенную модель и обучение под параметры Optuna

В `hw_1/hw_1.ipynb` в ячейке импортов добавить `from itertools import permutations`.

Заменить `ImprovedMLP` из пункта 6 на сигнатуру:

```python
class ImprovedMLP(nn.Module):
    def __init__(self, input_size, widths, order, p=0.0, activation='Tanh'):
```

Внутри для каждого `width` из `widths` создать блок:

```python
block = {
    'BN': nn.BatchNorm1d(width),
    'D': nn.Dropout(p),
    'Act': activations[activation](),
}
```

и добавлять в `nn.Sequential` операции в порядке токенов из `order.split()`. Токен активации во всех строках порядка — `'Act'`; конкретная функция берётся из уже существующего словаря `activations` (`ReLU`, `LeakyReLU`, `Tanh`, `Sigmoid`). После всех скрытых блоков оставить `nn.Linear(widths[-1], 1)` и `torch.sigmoid` в `forward`. Если `p=0` или в `order` нет `'D'`, Dropout не влияет на прямой проход.

Заменить сигнатуру обучения на:

```python
def train_improved(widths, order, p, activation, lr, batch_size, num_epochs=60):
```

Она создаёт `ImprovedMLP(input_size, widths, order, p, activation)`, вызывает `set_seed()`, создаёт train-loader через существующий `get_train_loader(train_dataset, batch_size)` и обучает через существующий `train_model(..., val_dataloader, lr, num_epochs)`. Все старые вызовы `train_improved`, `compare_blocks` и обращения к `base_widths`/`params` из прежних подборов удалить; их заменяют шаги ниже.

### 2. Заменить последовательные подборы одним совместным Optuna-поиском

Удалить старые `improved_objective`, `improved_study`, `base_widths`, ручной перебор `architectures` и старый `dropout_objective`. Вместо них вставить один study для минимизации минимальной BCE на валидации:

```python
def joint_objective(trial):
    n_layers = trial.suggest_int('n_layers', 1, 4)
    widths = [
        trial.suggest_categorical(f'width_{i}', [32, 64, 128])
        for i in range(n_layers)
    ]
    activation = trial.suggest_categorical('activation', list(activations))
    use_bn = trial.suggest_categorical('use_bn', [False, True])
    use_dropout = trial.suggest_categorical('use_dropout', [False, True])
    p = trial.suggest_float('p', 0.005, 0.3, log=True) if use_dropout else 0.0

    components = (['BN'] if use_bn else []) + (['D'] if use_dropout else []) + ['Act']
    order_choices = [' '.join(perm) for perm in permutations(components)]
    order = trial.suggest_categorical('order', order_choices)

    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [64, 128, 256])

    model, history = train_improved(
        widths, order, p, activation, lr, batch_size, num_epochs=60
    )
    val_loss, val_preds = evaluate(model, val_dataloader)
    trial.set_user_attr('epoch', int(history['val'].idxmin()))
    trial.set_user_attr('n_params', sum(p.numel() for p in model.parameters()))
    trial.set_user_attr('val_f1', f1_score(y_val, val_preds))
    return history['val'].min()
```

Запустить `optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))` и `study.optimize(joint_objective, n_trials=50)`. Направление по умолчанию — минимизация. В поиске не использовать тестовую выборку и не применять pruning: у всех конфигураций одинаковый бюджет 60 эпох, а `train_model` возвращает веса с минимальной BCE на валидации.

Добавить функцию восстановления конфигурации из `study.best_params`:

```python
def joint_config(params):
    return {
        'widths': [params[f'width_{i}'] for i in range(params['n_layers'])],
        'activation': params['activation'],
        'lr': params['lr'],
        'batch_size': params['batch_size'],
        'order': params['order'],
        'p': params.get('p', 0.0),
    }
```

Вывести таблицу лучших trial: архитектура (`widths` через `→`), `activation`, `order`, `p`, `lr`, `batch_size`, `epoch`, число параметров, `val_loss`, `val_f1`; сортировка по `val_loss`. Если `p` не задан в trial (Dropout выключен), в таблице печатать `0.0`.

### 3. Контрольно проверить расположение BN/Dropout и значение `p` вокруг лучшей конфигурации

Зафиксировать из `joint_best = joint_config(study.best_params)` параметры `widths`, `activation`, `lr`, `batch_size`. Для контрольного сравнения порядка операций использовать `p_ref = joint_best['p'] if joint_best['p'] > 0 else 0.05`; одинаковый `p_ref` нужен, чтобы сравнение расположения слоёв не смешивалось с разным уровнем регуляризации.

Заменить `compare_blocks` на функцию без глобального `params`:

```python
def compare_blocks(widths, order, p, activation, lr, batch_size):
    model, history = train_improved(
        widths, order, p, activation, lr, batch_size, num_epochs=60
    )
    loss, preds = evaluate(model, val_dataloader)
    losses = history['val']
    return {
        'Параметры': sum(p.numel() for p in model.parameters()),
        'BCE на 5-й эпохе': losses.loc[5],
        'Лучшая эпоха': losses.idxmin(),
        'BCE': loss,
        'F1': f1_score(y_val, preds),
        'Макс. рост BCE': losses.diff().loc[21:].max(),
    }, losses
```

Сравнить 11 порядков с токеном `'Act'` вместо названия активации:

```python
orders = [
    'Act',
    'BN Act', 'Act BN',
    'D Act', 'Act D',
    'BN D Act', 'BN Act D', 'D BN Act', 'D Act BN', 'Act BN D', 'Act D BN'
]
```

Для каждого порядка вызвать `compare_blocks(joint_best['widths'], order, p_ref, joint_best['activation'], joint_best['lr'], joint_best['batch_size'])`, собрать таблицу метрик и график BCE по эпохам для вариантов с обоими слоями (как в текущем ноутбуке). Выбрать `best_order` по минимальной BCE на валидации. Отдельно выбрать `best_dropout_order` — порядок с минимальной BCE среди строк, где есть `'D'`.

Для `best_dropout_order` провести grid-поиск `p` при тех же `widths`, `activation`, `lr`, `batch_size` по значениям:

```python
[0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
```

Использовать `optuna.samplers.GridSampler({'p': p_grid}, seed=42)`; objective вызывает `train_improved` с фиксированным `best_dropout_order` и возвращает `history['val'].min()`, сохраняя в user attrs `epoch` и `n_params`. Вывести таблицу `p` и BCE.

Собрать кандидатов на финальную модель без использования теста: конфигурацию `joint_best`, конфигурацию `best_order` при `p_ref`, а также каждую конфигурацию из `p`-grid для `best_dropout_order`. Для каждого кандидата использовать уже полученную минимальную BCE на валидации (для `p=0` в grid — результат соответствующего trial; не переобучать повторно). Выбрать `final_config` с минимальной BCE на валидации. Если в `best_order` нет `'D'`, его `p` в конфигурации равен `0.0`; если grid выбрал `p=0`, Dropout остаётся в порядке, но с нулевой вероятностью отключения.

### 4. Обучить финальную модель и обновить выводы

Обучить `final_config` на 120 эпохах:

```python
improved, improved_history = train_improved(**final_config, num_epochs=120)
```

Оставить график `plot_loss(improved_history)`, строку с лучшей эпохой, вызов `test_model(improved, test_dataloader)` и итоговую сравнительную таблицу «Бейзлайн / Улучшенная MLP». В таблицу добавить число параметров улучшенной модели; метрики на тесте считать только один раз для выбранной по валидации модели.

Переписать markdown-тексты пункта 6 и финальные «ВЫВОДЫ» по фактическим результатам выполнения: лучшая архитектура и гиперпараметры joint-поиска, найденное расположение BN/Dropout и `p`, влияние на BCE/F1/устойчивость кривой, итоговые метрики на тесте и сравнение с бейзлайном. Числа брать из выведенных таблиц и classification report, не переносить старые значения из удалённых экспериментов.

## Critical files & anchors

- `hw_1/hw_1.ipynb`, ячейка импортов: добавить `permutations`.
- `hw_1/hw_1.ipynb`, `ImprovedMLP`, `train_improved`, `train_model`, `evaluate`: переиспользовать существующие циклы, `activations`, `get_train_loader`, `plot_loss`, `test_model`; менять только интерфейс улучшенной модели и её вызовы.
- `hw_1/hw_1.ipynb`, пункт 6 начиная с `ImprovedMLP` и до финальных выводов: заменить последовательные `improved_study`, `orders`, `architectures`, `dropout_study` на шаги 2–4.

## Verification

1. Выполнить ноутбук целиком из корня проекта:

```bash
.venv/bin/jupyter execute hw_1/hw_1.ipynb --inplace --timeout=3600
```

Ожидается завершение без ошибок и сохранённые outputs.

2. Проверить по outputs:
   - joint study содержит 50 завершённых trial;
   - таблица расположения содержит 11 строк, таблица `p` — 8 строк;
   - финальная модель обучена 120 эпох, `classification_report` выведен;
   - итоговая таблица содержит бейзлайн и улучшенную модель с фактическими метриками;
   - выводы в markdown совпадают с числами в таблицах и не ссылаются на удалённые study.

3. Проверить отсутствие утечки теста: `test_dataloader`/`y_test` не используются в `joint_objective`, `compare_blocks`, `GridSampler` и при выборе `final_config`; тест вызывается только для бейзлайна и финальной улучшенной модели.

## Assumptions & contingencies

- Бюджет поиска: 50 trial по 60 эпох; финальная модель — 120 эпох (выбрано пользователем).
- Если `joint_best` не использует Dropout, для контрольного сравнения порядка слоёв берётся `p_ref=0.05`, а затем `p` отдельно перебирается для лучшего порядка с `'D'`.
- Если `p`-grid или `best_order` не даёт конфигурацию лучше `joint_best` по BCE на валидации, финальной остаётся `joint_best`; качество на тесте не используется для выбора.
- Тестовая выборка остаётся нетронутой до финальной оценки; возможное отсутствие роста accuracy на тесте при улучшении BCE на валидации фиксируется в выводах без подгонки порога или гиперпараметров по тесту.
