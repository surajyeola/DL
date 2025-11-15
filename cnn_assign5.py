# Build a CNN for Image Classification
# Build a simple CNN (e.g., 2conv layers + FC) for CIFAR-10 or MNIST.
# Compare with MLP performance.
# Use basic data augmentation

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Input, RandomFlip, RandomRotation, RandomZoom,Conv2D, MaxPooling2D
from tensorflow.keras.datasets import cifar10
import matplotlib.pyplot as plt
import numpy as np

# 1. Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# 2. Scale the data between 0 and 1 
x_train = x_train / 255.0 
x_test = x_test / 255.0 

# 3. Flatten the images 
y_train = y_train.flatten()
y_test = y_test.flatten()

print("Training data shape:", x_train.shape)
print("Testing data shape:", x_test.shape)

# 4. Data Augmentation
data_augmentation = Sequential([
    RandomFlip("horizontal"),
    RandomRotation(0.1),
    RandomZoom(0.1)
])

# 5. Now build the CNN model.
model=Sequential([
    data_augmentation,
    Conv2D(32, (3,3), activation='relu', input_shape=(32, 32, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

model.summary() 

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 6. Train CNN Model
history=model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    epochs=10,
    batch_size=64
)

# 7. Now build the MLP model.
mlp_model = Sequential([
    Flatten(input_shape=(32, 32, 3)),
    Dense(512, activation='relu'),
    Dense(256, activation='relu'),
    Dense(10, activation='softmax')
])

mlp_model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

mlp_model.summary()

# 8. Train MLP Model
history_mlp = mlp_model.fit(
    x_train, y_train,
    epochs=10,
    validation_data=(x_test, y_test),
    batch_size=64
)

# 11. Evaluate models
cnn_loss, cnn_acc = model.evaluate(x_test, y_test)
mlp_loss, mlp_acc = mlp_model.evaluate(x_test, y_test)

print(f"\nCNN Accuracy: {cnn_acc * 100:.2f}%")
print(f"MLP Accuracy: {mlp_acc * 100:.2f}%")

# 10. Plot Loss and Accuracy
plt.figure(figsize=(12, 5))

# --- Accuracy Curve ---
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='CNN Train')
plt.plot(history.history['val_accuracy'], label='CNN Val')
plt.plot(history_mlp.history['accuracy'], label='MLP Train')
plt.plot(history_mlp.history['val_accuracy'], label='MLP Val')
plt.title('Model Accuracy Comparison')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# --- Loss Curve ---
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='CNN Train')
plt.plot(history.history['val_loss'], label='CNN Val')
plt.plot(history_mlp.history['loss'], label='MLP Train')
plt.plot(history_mlp.history['val_loss'], label='MLP Val')
plt.title('Model Loss Comparison')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.show()

# 11. Predictions
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

predictions = model.predict(x_test)

plt.figure(figsize=(10, 10))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(x_test[i])
    pred_label = np.argmax(predictions[i])
    true_label = y_test[i]
    color = "green" if pred_label == true_label else "red"
    plt.title(f"Pred: {class_names[pred_label]}\nTrue: {class_names[true_label]}", color=color)
    plt.axis('off')

plt.suptitle("CNN Model Predictions on Test Images")
plt.show()