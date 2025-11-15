# Implement an RNN for Text Classification
# Use IMDB sentiment classification dataset.
# Implement a Simple RNN for binary classification.
# Plot accuracy and loss curves + Example Predictions

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.datasets import imdb

# -------------------------------
# 1. Load IMDB Dataset
# -------------------------------
max_words = 10000     # Top 10k words
max_len = 200         # Max review length

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=max_words)
word_index = imdb.get_word_index()     # For decoding predictions

index_to_word = {v+3: k for k, v in word_index.items()}
index_to_word[0] = "<PAD>"
index_to_word[1] = "<START>"
index_to_word[2] = "<UNK>"
index_to_word[3] = "<UNUSED>"

print(f"Training samples: {len(x_train)}")
print(f"Testing samples : {len(x_test)}")

# -------------------------------
# 2. Pad sequences
# -------------------------------
x_train = sequence.pad_sequences(x_train, maxlen=max_len)
x_test  = sequence.pad_sequences(x_test, maxlen=max_len)

# -------------------------------
# 3. Build the RNN model
# -------------------------------
model = models.Sequential([
    layers.Embedding(input_dim=max_words, output_dim=64, input_length=max_len),
    layers.SimpleRNN(64),
    layers.Dense(1, activation='sigmoid')
])

# -------------------------------
# 4. Compile
# -------------------------------
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# -------------------------------
# 5. Train model
# -------------------------------
history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.1,
    verbose=1
)

# -------------------------------
# 6. Evaluate
# -------------------------------
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest Accuracy: {acc*100:.2f}%")

# -------------------------------
# 7. Plot Loss & Accuracy
# -------------------------------
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("Loss vs Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title("Accuracy vs Epochs")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.show()

# -------------------------------
# 8. Example Predictions
# -------------------------------

def decode_review(encoded_review):
    """Convert word indices back to English words"""
    return " ".join([index_to_word.get(i, "?") for i in encoded_review])

# Pick 5 random samples from test set
samples = np.random.randint(0, len(x_test), 5)

print("\n--- Example Predictions ---\n")

for idx in samples:
    review = x_test[idx]
    prediction = model.predict(np.array([review]))[0][0]

    sentiment = "Positive 😀" if prediction >= 0.5 else "Negative 😞"

    print(f"Review #{idx}")
    print("Decoded Review:")
    print(decode_review(review)[:300], "...")   # Print first 300 chars only
    print(f"Prediction Score: {prediction:.4f}")
    print(f"Predicted Sentiment: {sentiment}")
    print("-" * 60)
