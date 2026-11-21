import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score

# Загрузка данных
data = loadmat('mixoutALL_shifted.mat')

# mixout (данные) и consts (метки)
samples = data['mixout'][0]  # Массив ячеек с образцами
consts = data['consts']
labels = consts[0, 0]['charlabels'].flatten()  # Истинные метки (буквы)

# Преобразование: каждый образец — матрица 3xT, усредняем по времени
# Получаем один вектор из 3-х чисел (x, y, force) на каждый образец
X = np.array([np.mean(sample, axis=1) for sample in samples])

# Масштабирование признаков
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Размерность данных после преобразования: {X_scaled.shape}")

# Кластеризация тремя алгоритмами
# KMeans
kmeans = KMeans(n_clusters=len(np.unique(labels)), random_state=42, n_init=10)
labels_kmeans = kmeans.fit_predict(X_scaled)

# DBSCAN
dbscan = DBSCAN(eps=0.5, min_samples=5)
labels_dbscan = dbscan.fit_predict(X_scaled)

# AgglomerativeClustering
agglo = AgglomerativeClustering(n_clusters=len(np.unique(labels)))
labels_agglo = agglo.fit_predict(X_scaled)

# Оценка качества (Silhouette Score — чем выше, тем лучше)
# Учитываем только случаи, где алгоритм выделил больше одного кластера
def safe_silhouette(X, labels):
    unique_labels = set(labels)
    if len(unique_labels) < 2:
        return float('nan')
    return silhouette_score(X, labels)

print("\n--- Результаты ---")
print(f"KMeans Silhouette: {safe_silhouette(X_scaled, labels_kmeans):.4f}")
print(f"DBSCAN Silhouette: {safe_silhouette(X_scaled, labels_dbscan):.4f}")
print(f"Agglomerative Silhouette: {safe_silhouette(X_scaled, labels_agglo):.4f}")

# Визуализация (график рассеяния по первым двум признакам)
plt.figure(figsize=(12, 4))

plt.subplot(131)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels_kmeans, cmap='viridis', s=10)
plt.title('KMeans')
plt.xlabel('X')
plt.ylabel('Y')

plt.subplot(132)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels_dbscan, cmap='viridis', s=10)
plt.title('DBSCAN')
plt.xlabel('X')

plt.subplot(133)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels_agglo, cmap='viridis', s=10)
plt.title('Agglomerative')
plt.xlabel('X')

plt.tight_layout()
plt.show()