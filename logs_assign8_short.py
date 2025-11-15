# Hyper parameter Tuning and Model Comparison
# Choose any data set and architecture.
# Experiment with learning rate, batch size, number of layers, etc.
# Use tools like TensorBoard or WandB to log results.
# Write a short report comparing configurations.

import tensorflow as tf # type: ignore
from tensorflow.keras import layers,models # type: ignore
from tensorflow.keras.callbacks import TensorBoard # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore


(X_train,y_train) , (X_test, y_test) = tf.keras.datasets.mnist.load_data()

X_train = X_train.reshape(-1 , 28*28).astype('float32') / 255.0
X_test = X_test.reshape(-1 , 28*28).astype('float32') / 255.0

def model_build():
    model = models.Sequential([
        layers.Dense(64,activation = 'relu',input_shape = (28*28,)),
        layers.Dense(10,activation='softmax')
    ])
    return model

learning_rates = [0.001 , 0.005]
batch_size = [128 , 64]

for lr in learning_rates:
    for bs in batch_size:
        print(f"Learning Rate : {lr} and Batch Size : {bs}")
        model = model_build()
        model.compile(optimizer = Adam(learning_rate = lr),
                      loss = 'sparse_categorical_crossentropy',
                      metrics = ['accuracy'])
        
        log_dir = f"logs/lr{lr}_b{bs}"
        tensorboad_cb = TensorBoard(log_dir = log_dir)

        model.fit(X_train,y_train,epochs = 3 , batch_size = bs, validation_split = 0.1,callbacks =[ tensorboad_cb ], verbose = 1)
