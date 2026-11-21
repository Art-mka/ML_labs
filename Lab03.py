import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import SelectKBest, f_regression

print("Загрузка данных...")
df = pd.read_csv('cup98LRN.txt', low_memory=False)

y = df['TARGET_B'].values
X = df.drop(columns=['TARGET_B', 'CONTROLN'])

# Оставляем только числовые признаки и заполняем пропуски средним
X = X.select_dtypes(include=[np.number])
X = X.fillna(X.mean())

# Стандартизация признаков
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Разделение на TRAIN (Обучающая выборка) и TEST (Тестовая выборка)
print("Разделение выборки...")
indices = np.arange(X.shape[0])
np.random.seed(42)
np.random.shuffle(indices)

test_size = int(X.shape[0] * 0.2)
test_indices = indices[:test_size]
train_indices = indices[test_size:]

X_train, X_test = X[train_indices], X[test_indices]
y_train, y_test = y[train_indices], y[test_indices]

# Отбор признаков (Ускорение)
print("Отбор признаков...")
selector = SelectKBest(score_func=f_regression, k=50)
X_train_selected = selector.fit_transform(X_train, y_train) # fit только на train, чтобы не было утечки данных
X_test_selected = selector.transform(X_test)

print(f"Train shape: {X_train_selected.shape}, Test shape: {X_test_selected.shape}")

print("\nЛинейная регрессия")
lr_model = LinearRegression()
lr_model.fit(X_train_selected, y_train)

lr_score = lr_model.score(X_test_selected, y_test)
print(f"Точность линейной регрессии (R²) на тесте: {lr_score:.4f}")

print("\nПолиномиальная регрессия")
degrees = [1, 2]
train_scores_poly = []
test_scores_poly = []

for degree in degrees:
    print(f"Обучение для степени {degree}...")
    model = make_pipeline(PolynomialFeatures(degree), Ridge(alpha=0.1))
    model.fit(X_train_selected, y_train)
    
    train_scores_poly.append(model.score(X_train_selected, y_train))
    test_scores_poly.append(model.score(X_test_selected, y_test))
    print(f"  Train R² = {train_scores_poly[-1]:.4f}, Test R² = {test_scores_poly[-1]:.4f}")

plt.figure(figsize=(10, 6))
plt.plot(degrees, train_scores_poly, marker='o', label='Train R²')
plt.plot(degrees, test_scores_poly, marker='s', label='Test R²')
plt.xlabel('Степень полинома')
plt.ylabel('Точность (R²)')
plt.title('Зависимость точности от степени полинома')
plt.legend()
plt.grid(True)
plt.show()

print("\nРегуляризация")
alphas = [0.001, 0.01, 0.1, 1, 10, 100]
train_scores_ridge = []
test_scores_ridge = []

for alpha in alphas:
    print(f"Обучение для alpha={alpha}...")
    model = make_pipeline(PolynomialFeatures(degree=2), Ridge(alpha=alpha))
    model.fit(X_train_selected, y_train)
    
    train_scores_ridge.append(model.score(X_train_selected, y_train))
    test_scores_ridge.append(model.score(X_test_selected, y_test))
    print(f"  Train R² = {train_scores_ridge[-1]:.4f}, Test R² = {test_scores_ridge[-1]:.4f}")

plt.figure(figsize=(10, 6))
plt.plot(alphas, train_scores_ridge, marker='o', label='Train R²')
plt.plot(alphas, test_scores_ridge, marker='s', label='Test R²')
plt.xscale('log')
plt.xlabel('Коэффициент регуляризации (alpha)')
plt.ylabel('Точность (R²)')
plt.title('Зависимость точности от коэффициента регуляризации')
plt.legend()
plt.grid(True)
plt.show()

print("\nГотово!")