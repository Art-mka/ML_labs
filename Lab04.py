import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score

# Отключаем предупреждение о недостижении сходимости для чистоты вывода
warnings.filterwarnings("ignore", category=ConvergenceWarning)

print("Загрузка данных...")
from ucimlrepo import fetch_ucirepo

dataset = fetch_ucirepo(id=257) 

X = dataset.data.features.values
y = dataset.data.targets.values.ravel()

le = LabelEncoder()
y = le.fit_transform(y)

print(f"Данные успешно загружены.")
print(f"Количество признаков: {X.shape[1]}, количество примеров: {X.shape[0]}\n")

# Разделение на TRAIN и TEST
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Размер обучающей выборки (Train): {X_train.shape}")
print(f"Размер тестовой выборки (Test): {X_test.shape}\n")

# Масштабирование признаков (SCALING)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("--- Обучение базовых моделей ---")
# Perceptron (однослойный)
perceptron = Perceptron(max_iter=1000, random_state=42)
perceptron.fit(X_train_scaled, y_train)

# MLPClassifier (многослойный)
mlp = MLPClassifier(hidden_layer_sizes=(10,), max_iter=5000, random_state=42)
mlp.fit(X_train_scaled, y_train)

# Проверка точности на тестовой выборке
perceptron_acc = accuracy_score(y_test, perceptron.predict(X_test_scaled))
mlp_acc = accuracy_score(y_test, mlp.predict(X_test_scaled))

print(f"Точность Перцептрона (Perceptron): {perceptron_acc:.4f}")
print(f"Точность Многослойного перцептрона (MLP): {mlp_acc:.4f}\n")

print("--- Запуск экспериментов с MLPClassifier ---")

# Коэффициент обучения (learning_rate_init)
learning_rates = [0.001, 0.01, 0.1, 1.0, 10.0] 
lr_scores = []
for lr in learning_rates:
    model = MLPClassifier(hidden_layer_sizes=(100,), learning_rate_init=lr, max_iter=5000, random_state=42)
    model.fit(X_train_scaled, y_train)
    lr_scores.append(accuracy_score(y_test, model.predict(X_test_scaled)))

plt.figure(figsize=(10, 4))
plt.plot(learning_rates, lr_scores, marker='o')
plt.xscale('log')
plt.xlabel('Коэффициент обучения (лог. шкала)')
plt.ylabel('Точность на тесте')
plt.title('Зависимость точности от коэффициента обучения')
plt.grid(True)
plt.show()

# Регуляризация (alpha)
alphas = [0.001, 0.01, 0.1, 1.0, 10.0] 
alpha_scores = []
for a in alphas:
    model = MLPClassifier(hidden_layer_sizes=(100,), alpha=a, max_iter=5000, random_state=42)
    model.fit(X_train_scaled, y_train)
    alpha_scores.append(accuracy_score(y_test, model.predict(X_test_scaled)))

plt.figure(figsize=(10, 4))
plt.plot(alphas, alpha_scores, marker='s', color='orange')
plt.xscale('log')
plt.xlabel('Параметр регуляризации Alpha (лог. шкала)')
plt.ylabel('Точность на тесте')
plt.title('Зависимость точности от параметра регуляризации')
plt.grid(True)
plt.show()

# Функция оптимизации (solver)
solvers = ['lbfgs', 'sgd', 'adam']
solver_scores = []
for s in solvers:
    model = MLPClassifier(hidden_layer_sizes=(100,), solver=s, max_iter=5000, random_state=42)
    model.fit(X_train_scaled, y_train)
    solver_scores.append(accuracy_score(y_test, model.predict(X_test_scaled)))

plt.figure(figsize=(8, 4))
plt.bar(solvers, solver_scores, color=['blue', 'green', 'red'])
plt.xlabel('Функция оптимизации (Solver)')
plt.ylabel('Точность на тесте')
plt.title('Зависимость точности от функции оптимизации')
plt.show()

print("\n--- Итоговый анализ лучших параметров ---")
best_lr = learning_rates[np.argmax(lr_scores)]
best_alpha = alphas[np.argmax(alpha_scores)]
best_solver = solvers[np.argmax(solver_scores)]
print(f"Лучший коэффициент обучения (Learning Rate): {best_lr}")
print(f"Лучший параметр регуляризации (Alpha): {best_alpha}")
print(f"Лучшая функция оптимизации (Solver): {best_solver}")