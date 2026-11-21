import tensorflow as tf
import numpy as np

print("Загрузка модели из файла...")
model = tf.keras.models.load_model('model.h5')

# Загрузка данных для проверки (тестовая выборка)
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

print("\nПроверка точности на всей тестовой выборке:")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Точность модели: {test_acc * 100:.2f}%")

print("\nПроверка на одной случайной картинке:")
index = 20
image = x_test[index]
true_label = y_test[index]

# Делаем предсказание
prediction = model.predict(np.expand_dims(image, axis=0), verbose=0)
predicted_label = np.argmax(prediction)

print(f"Настоящая цифра на картинке: {true_label}")
print(f"Модель предсказала: {predicted_label}")

if true_label == predicted_label:
    print("Модель угадала")
else:
    print("Модель ошиблась")