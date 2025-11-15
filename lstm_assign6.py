# Implement an LSTM for Text Classification
# Use IMDB sentiment classification dataset.
# Implement an LSTM for binary classification.
# Plot accuracy and visualize example predictions.

# ---------- imports ----------
import numpy as np 
import matplotlib.pyplot as plt
import tensorflow as tf 
from tensorflow import keras 
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Embedding,LSTM,Dense,Dropout 

# ---------- hyperparameters ----------
max_words = 10000 
max_len=500 

# ---------- 1. Load IMDB dataset ----------
(x_train,y_train),(x_test,y_test) = imdb.load_data(num_words=max_words)
print(f"Dataset Loaded:\n Train samples: {len(x_train)}\n Test samples: {len(x_test)}")

# ---------- 2. Pad sequences ----------
x_train = sequence.pad_sequences(x_train,maxlen=max_len)
x_test= sequence.pad_sequences(x_test,maxlen=max_len)

print(f"Training data shape: {x_train.shape}")
print(f"Testing data shape: {x_test.shape}")

# ---------- 3. Build model ----------
model=Sequential([
    Embedding(input_dim=max_words,output_dim=128,input_length=max_len),
    LSTM(128,return_sequences=True),
    Dropout(0.2),
    LSTM(64,return_sequences=False),
    Dropout(0.2),
    Dense(1,activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary() 

# ---------- 4. Train model ----------
history=model.fit(
    x_train,y_train,
    epochs=5,
    validation_data=(x_test,y_test),
    batch_size=64,
    verbose=1   
)

# ---------- 5. Final evaluation on test set ----------

test_loss,test_acc=model.evaluate(x_test,y_test)
print(f"\nTest Accuracy: {test_acc*100:.2f} %")

# ---------- 6. Plot training curves ----------

print(f"\nTest Accuracy: {test_acc*100:.2f} %")

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['loss'],label="Training Loss")
plt.plot(history.history['val_loss'],label="validastion Loss")
plt.title("Loss vs Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'],label="Training Accuracy")
plt.plot(history.history['val_accuracy'],label="Validation Accuracy")
plt.title("Accuracy vs Epochs")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# ---------- 7. Example predictions ----------
# decode a mapping to convert indices back to words (optional, helpful for plotting predictions)
word_index = imdb.get_word_index()               # dictionary mapping word->index
index_to_word = {i+3: w for w, i in word_index.items()}  # offset by 3 per Keras IMDB convention
index_to_word[0] = "<PAD>"
index_to_word[1] = "<START>"
index_to_word[2] = "<UNK>"

# Predict on a few test examples and display text + predicted prob
probs = model.predict(x_test[:5])
for i in range(5):
    text = " ".join(index_to_word.get(idx, '?') for idx in x_test[i] if idx != 0)  # filter padding 0
    print(f"\nReview {i}:\nPred prob (positive): {probs[i][0]:.4f}\nTrue label: {y_test[i]}\nText snippet: {text[:400]}...")
