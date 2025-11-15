# Experiment with Regularization Techniques
# Train a model with and without L2 regularization.
# Add Dropout and compare performance.
# Visualize training/validation loss and accuracy.

import tensorflow as tf 
import numpy as np
import matplotlib.pyplot as plt 
from tensorflow import keras 
from tensorflow.keras.layers import Dense,Dropout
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

# 4. Now build the sequential model i.e feed forward neural network.
def build_base_model():
    model=Sequential([
        Dense(256,activation='relu',input_shape=(784,)),
        Dense(128,activation='relu'),
        Dense(64,activation='relu'),
        Dense(10,activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# 5. model with l2 regularization
def build_l2_model():
    model=Sequential([
        Dense(256,activation='relu',input_shape=(784,),kernel_regularizer=l2(0.001)),
        Dense(128,activation='relu',kernel_regularizer=l2(0.001)),
        Dense(64,activation='relu',kernel_regularizer=l2(0.001)),
        Dense(10,activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model 

# 6. Build model with Dropout
def build_dropout_model():
    model=Sequential([
        Dense(256,activation='relu',input_shape=(784,)),
        Dropout(0.5),
        Dense(128,activation='relu'),
        Dropout(0.5),
        Dense(64,activation='relu'),
        Dropout(0.5),
        Dense(10,activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model 

# 7. Build all models
base_model=build_base_model()
l2_model=build_l2_model()
dropout_model=build_dropout_model()

# 8. Train Base model
history_base=base_model.fit(
    x_train,y_train,
    epochs=20,
    batch_size=32,
    validation_data=(x_test, y_test)
)

# 9. Train L2 Regularised model
history_l2=l2_model.fit(
    x_train,y_train,
    epochs=20,
    batch_size=32,
    validation_data=(x_test, y_test)
)

# 10. Train Dropout model
history_dropout = dropout_model.fit(
    x_train,y_train,
    epochs=20,
    batch_size=32,
    validation_data=(x_test, y_test)
)

# 11. Evaluate models
base_accuracy=base_model.evaluate(x_test,y_test,verbose=0)[1]
l2_accuracy=l2_model.evaluate(x_test,y_test,verbose=0)[1]
dropout_accuracy=dropout_model.evaluate(x_test,y_test,verbose=0)[1]
print("****Model accuracies****")
print(f"Base Model Test Accuracy: {base_accuracy*100:.2f}%")
print(f"L2 Regularized Model Test Accuracy: {l2_accuracy*100:.2f}%")
print(f"Dropout Model Test Accuracy: {dropout_accuracy*100:.2f}%")

# 12. Plot Loss and Accuracy
plt.figure(figsize=(12, 6))

# --- Accuracy Curve ---
plt.subplot(1, 2, 1)
plt.plot(history_base.history['val_accuracy'], label='Base Model')
plt.plot(history_l2.history['val_accuracy'], label='L2 Regularized Model')
plt.plot(history_dropout.history['val_accuracy'], label='Dropout Model')
plt.title('Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# --- Loss Curve ---
plt.subplot(1, 2, 2)
plt.plot(history_base.history['val_loss'], label='Base Model')
plt.plot(history_l2.history['val_loss'], label='L2 Regularized Model')
plt.plot(history_dropout.history['val_loss'], label='Dropout Model')
plt.title('Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()