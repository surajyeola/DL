# Visualize and Compare Activation Functions
# Train the same MLP using Sigmoid, Tanh, and ReLU.
# Plot training speed, accuracy, and gradient flow.
# Discuss vanishing/exploding gradient issues.

import tensorflow as tf 
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras 
from tensorflow.keras.layers import Dense, Flatten,Dropout
from tensorflow.keras.models import Sequential  
from tensorflow.keras.regularizers import l2
from tensorflow.keras.datasets import fashion_mnist

# 1. Load MNIST dataset
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data() 

# 2. Scale the data between 0 and 1 
x_train = x_train / 255.0 
x_test = x_test / 255.0 

# 3. Flatten the images 
x_train = x_train.reshape(-1, 28 *28 )
x_test = x_test .reshape(-1, 28 *28 ) 

# 4. Now build function for sequential model 
def build_model(activation):
    model = Sequential([
        Dense(256, activation=activation, input_shape=(784,)),
        Dense(128, activation=activation),
        Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# 5. Train models
activations=['sigmoid','tanh','relu']
histories={}

for act in activations:
    print(f"\n🔹 Training model with activation: {act.upper()}")
    model = build_model(act)
    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=10,
        batch_size=128,
        verbose=1
    )
    histories[act] = history

# 6. Evaluate accuracies
for act in activations:
    final_acc = histories[act].history['val_accuracy'][-1]
    print(f"Final Validation Accuracy ({act.upper()}): {final_acc:.4f}")

# 7. Plot Loss and Accuracy
plt.figure(figsize=(14, 6))

# --- Accuracy Curve ---
plt.subplot(1, 2, 1)
for act in activations:
    plt.plot(histories[act].history['val_accuracy'], label=f'{act.upper()}')
plt.title('Validation Accuracy Comparison')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# --- Loss Curve ---
plt.subplot(1, 2, 2)
for act in activations:
    plt.plot(histories[act].history['val_loss'], label=f'{act.upper()}')
plt.title('Validation Loss Comparison')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.show()

# 8. calculate gradient flow
gradient_means = {}

for act in activations:
    print(f"\nComputing gradient flow for {act.upper()}")
    model = build_model(act)
    x_batch = x_train[:256]
    y_batch = y_train[:256]

    with tf.GradientTape() as tape:
        preds = model(x_batch, training=True)
        loss = tf.keras.losses.sparse_categorical_crossentropy(y_batch, preds)

    grads = tape.gradient(loss, model.trainable_variables)
    grad_norms = [tf.reduce_mean(tf.abs(g)).numpy() for g in grads if g is not None]
    gradient_means[act] = grad_norms

plt.figure(figsize=(10, 5))
for act in activations:
    plt.plot(gradient_means[act], label=f'{act.upper()}')
plt.title("Average Gradient Magnitude per Layer")
plt.xlabel("Layer Index")
plt.ylabel("Mean |Gradient|")
plt.legend()
plt.show()