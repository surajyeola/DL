# Build and Train a Feedforward Neural Network
# Use PyTorch or TensorFlow to build an MLP.
# Train on MNIST or Fashion-MNIST dataset.
# Tune hidden layers and activation functions.
# Report accuracy and loss curves.

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Sequential
from tensorflow.keras.datasets import fashion_mnist
import numpy as np 
import matplotlib.pyplot as plt

# 1. Load MNIST dataset
(x_train, y_train),(x_test, y_test)= fashion_mnist.load_data() 

# 2. Scale the data between 0 and 1 
x_train = x_train / 255.0 
x_test = x_test / 255.0 

# 3. Flatten the images 
x_train = x_train.reshape(-1, 28 * 28)
x_test = x_test.reshape(-1, 28 * 28)

# 4. Now build the sequential model i.e feed forward neural network.
model = Sequential([
     Dense(256,activation='relu', input_shape=(784,)),
     Dense(128, activation='relu'),
     Dense(64, activation='relu'),
     Dense(10,activation='softmax')
])

# 5. Compile model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 6. Train model
history = model.fit(
    x_train,y_train,
    epochs=20,
    # validation_split=0.2,
    batch_size=32,
    validation_data=(x_test, y_test)
)

# 7. Evaluate model
test_loss,test_acc = model.evaluate(x_test,y_test)
print(f"Test Accuracy: {test_acc}")
print(f"Test Loss: {test_loss}")

# 8. Plot Loss and Accuracy
plt.figure(figsize=(12,6))

# --- Accuracy Curve ---
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')   
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# --- Loss Curve ---
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()
