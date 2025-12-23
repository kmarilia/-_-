import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

# 1. ПОДГОТОВКА ДАТАСЕТА

print("=" * 60)
print("ПОДГОТОВКА ДАТАСЕТА")
print("=" * 60)

# Исходные данные о танцевальных стилях

raw_data = {
    'style': ['Балет', 'Хип-хоп', 'Jazz Funk', 'Контемпорари', 'Латино', 'Вог',
              'Брейк-данс', 'Поппинг', 'Lady Style', 'Крамп', 'Тверк', 'RnB',
              'Танго', 'Сальса', 'Трайбл'],
    'tempo': [85, 90, 95, 70, 88, 92, 98, 92, 85, 95, 88, 75, 80, 92, 65],
    'coordination': [95, 75, 85, 80, 80, 90, 88, 85, 75, 80, 70, 75, 85, 85, 75],
    'flexibility': [90, 60, 75, 85, 75, 70, 65, 60, 80, 55, 75, 70, 70, 75, 90],
    'strength': [80, 70, 75, 65, 70, 65, 85, 75, 60, 90, 75, 55, 65, 70, 70],
    'balance': [92, 65, 70, 75, 80, 85, 75, 70, 75, 65, 70, 75, 88, 80, 85],
    'complexity': [92, 72, 80, 75, 78, 82, 85, 76, 71, 81, 70, 65, 80, 79, 78]
}

df = pd.DataFrame(raw_data)
print(f"\nИсходный датасет ({len(df)} строк):")
print(df)

# Синтез дополнительных данных для увеличения размера датасета
print("\nСинтез дополнительных данных...")
np.random.seed(42)

# Создание вариаций существующих данных с шумом
augmented_data = []
for _ in range(200):
    idx = np.random.randint(0, len(df))
    row = df.iloc[idx].copy()

    # Добавляем случайный шум
    noise_tempo = np.random.normal(0, 3)
    noise_coord = np.random.normal(0, 3)
    noise_flex = np.random.normal(0, 3)
    noise_str = np.random.normal(0, 3)
    noise_bal = np.random.normal(0, 3)

    augmented_row = {
        'style': row['style'] + f' (вариация)',
        'tempo': max(0, min(100, row['tempo'] + noise_tempo)),
        'coordination': max(0, min(100, row['coordination'] + noise_coord)),
        'flexibility': max(0, min(100, row['flexibility'] + noise_flex)),
        'strength': max(0, min(100, row['strength'] + noise_str)),
        'balance': max(0, min(100, row['balance'] + noise_bal)),
        'complexity': max(0, min(100, row['complexity'] + np.random.normal(0, 2)))
    }
    augmented_data.append(augmented_row)

df_augmented = pd.concat([df, pd.DataFrame(augmented_data)], ignore_index=True)
print(f"Увеличенный датасет: {len(df_augmented)} строк")

# Подготовка X и y
X = df_augmented[['tempo', 'coordination', 'flexibility', 'strength', 'balance']].values
y = df_augmented['complexity'].values

# Нормализация данных
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
y_scaled = y / 100.0  # Нормализация сложности к [0, 1]

print(f"\nФигуры данных:")
print(f"  X_scaled: {X_scaled.shape}")
print(f"  y_scaled: {y_scaled.shape}")

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42
)

print(f"\nРазделение данных:")
print(f"  Обучение: {X_train.shape[0]} примеров")
print(f"  Тестирование: {X_test.shape[0]} примеров")

# 2. ПОСТРОЕНИЕ НЕЙРОННОЙ СЕТИ

print("\n" + "=" * 60)
print("ПОСТРОЕНИЕ НЕЙРОННОЙ СЕТИ")
print("=" * 60)

# Создание модели
model = models.Sequential([
    # Входной слой: 5 характеристик
    layers.Input(shape=(5,)),

    # Первый скрытый слой
    layers.Dense(64, activation='relu', name='hidden_1'),
    layers.Dropout(0.2, name='dropout_1'),

    # Второй скрытый слой
    layers.Dense(32, activation='relu', name='hidden_2'),
    layers.Dropout(0.2, name='dropout_2'),

    # Третий скрытый слой
    layers.Dense(16, activation='relu', name='hidden_3'),

    # Выходной слой: прогноз сложности (0-1)
    layers.Dense(1, activation='sigmoid', name='output')
])

# Компиляция модели
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',  # Mean Squared Error
    metrics=['mae']  # Mean Absolute Error
)

print("\nАрхитектура модели:")
model.summary()

# 3. ОБУЧЕНИЕ НЕЙРОННОЙ СЕТИ

print("\n" + "=" * 60)
print("ОБУЧЕНИЕ НЕЙРОННОЙ СЕТИ")
print("=" * 60)

# Ранняя остановка для предотвращения переобучения
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True,
    verbose=1
)

# Обучение модели
history = model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=4,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

print("\n✓ Модель обучена!")

# 4. ОЦЕНКА МОДЕЛИ

print("\n" + "=" * 60)
print("ОЦЕНКА МОДЕЛИ")
print("=" * 60)

# Предсказания на тестовой выборке
y_pred = model.predict(X_test)

# Расчёт метрик
train_loss, train_mae = model.evaluate(X_train, y_train, verbose=0)
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)

print(f"\nМетрики обучения:")
print(f"  Loss (обучение): {train_loss:.6f}")
print(f"  MAE (обучение): {train_mae:.6f}")

print(f"\nМетрики тестирования:")
print(f"  Loss (тестирование): {test_loss:.6f}")
print(f"  MAE (тестирование): {test_mae:.6f}")

# Визуализация истории обучения
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('История функции потерь')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Training MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.title('История средней абсолютной ошибки')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png', dpi=100, bbox_inches='tight')
plt.show()

print("\n✓ Графики сохранены!")

# 5. ФУНКЦИИ ПРЕДСКАЗАНИЯ И АНАЛИЗА

print("\n" + "=" * 60)
print("ФУНКЦИИ ПРЕДСКАЗАНИЯ")
print("=" * 60)

def predict_complexity(tempo, coordination, flexibility, strength, balance):
    """
    Предсказывает сложность танца по его характеристикам.

    Параметры:
        tempo (0-100): Скорость выполнения движений
        coordination (0-100): Требуемая синхронизация конечностей
        flexibility (0-100): Необходимая гибкость
        strength (0-100): Требуемая мышечная выносливость
        balance (0-100): Способность сохранять равновесие

    Возвращает:
        dict: Словарь с предсказанной сложностью и рекомендациями
    """

    # Нормализация входных данных
    input_data = np.array([[tempo, coordination, flexibility, strength, balance]])
    input_scaled = scaler.transform(input_data)

    # Предсказание
    complexity_pred = model.predict(input_scaled, verbose=0)[0][0]
    complexity_percent = complexity_pred * 100

    # Определение уровня
    if complexity_percent < 30:
        level = 'Лёгкий'
        training_time = '2-4 недели'
        recommended_level = 'Начинающий'
    elif complexity_percent < 60:
        level = 'Средний'
        training_time = '2-3 месяца'
        recommended_level = 'Средний уровень'
    elif complexity_percent < 80:
        level = 'Сложный'
        training_time = '6-12 месяцев'
        recommended_level = 'Продвинутый'
    else:
        level = 'Экспертный'
        training_time = '1-3 года'
        recommended_level = 'Профессиональный'

    return {
        'complexity_percent': round(complexity_percent, 2),
        'level': level,
        'training_time': training_time,
        'recommended_level': recommended_level,
        'input': {
            'tempo': tempo,
            'coordination': coordination,
            'flexibility': flexibility,
            'strength': strength,
            'balance': balance
        }
    }

# Тестирование на известных стилях
print("\nТестирование на известных танцевальных стилях:")
print("-" * 60)

test_styles = [
    ('Балет', 85, 95, 90, 80, 92),
    ('Хип-хоп', 90, 75, 60, 70, 65),
    ('Jazz Funk', 95, 85, 75, 75, 70),
    ('Контемпорари', 70, 80, 85, 65, 75),
    ('Крамп', 95, 80, 55, 90, 65)
]

for style_name, tempo, coord, flex, strength, balance in test_styles:
    result = predict_complexity(tempo, coord, flex, strength, balance)
    print(f"\n{style_name}:")
    print(f"  Прогноз: {result['complexity_percent']}%")
    print(f"  Уровень: {result['level']}")
    print(f"  Рекомендуемый уровень: {result['recommended_level']}")
    print(f"  Время обучения: {result['training_time']}")

# 6. ИНТЕРАКТИВНЫЙ РЕЖИМ

print("\n" + "=" * 60)
print("ИНТЕРАКТИВНЫЙ РЕЖИМ")
print("=" * 60)
print("\nВы можете использовать функцию predict_complexity() для")
print("предсказания сложности любого танца.")
print("\nПример:")
print("  result = predict_complexity(tempo=85, coordination=90,")
print("                              flexibility=80, strength=75,")
print("                              balance=85)")
print("  print(result)")

# Сохранение модели
model.save('dance_complexity_model.h5')
print("\n✓ Модель сохранена в 'dance_complexity_model.h5'")

# 7. ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ

print("\n" + "=" * 60)
print("СТАТИСТИЧЕСКИЙ АНАЛИЗ")
print("=" * 60)

# Важность признаков (относительная влиять на выход)
print("\nОтносительная важность параметров:")
weights = model.layers[0].get_weights()[0]
importance = np.abs(weights).mean(axis=1)
importance = importance / importance.sum()

features = ['Темп', 'Координация', 'Гибкость', 'Сила', 'Баланс']
for feat, imp in zip(features, importance):
    print(f"  {feat}: {imp*100:.1f}%")

print("\n✓ Анализ завершён!")
print("=" * 60)