import tensorflow as tf
from tensorflow.keras import layers, models

# (MNIST - цифры от 0 до 9)
print("Загрузка данных...")
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Нормализация данных (чтобы значения были от 0 до 1)
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

print("Создание модели...")
model = models.Sequential([
    # Сверточный слой (ищет признаки на картинке)
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    # Слой подвыборки (уменьшает размер)
    layers.MaxPooling2D((2, 2)),
    # Выравнивание в один вектор
    layers.Flatten(),
    # Полносвязный слой
    layers.Dense(64, activation='relu'),
    # Выходной слой (цифры от 0 до 9)
    layers.Dense(10, activation='softmax')
])

# Компиляция модели
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("Начинаем обучение...")
model.fit(x_train, y_train, epochs=3, validation_data=(x_test, y_test))

model.save('model.h5')
print("Модель успешно сохранена в файл 'model.h5'")