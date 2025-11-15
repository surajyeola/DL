# Transfer Learning (ResNet50) — corrected, efficient, and ready to run
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ---------- User paths (change if needed) ----------
train_dir = "cat_dog_dataset/train"
validation_dir = "cat_dog_dataset/test"

# ---------- Image generators (use ResNet50 preprocess_input) ----------
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,   # important for ResNet50
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

batch_size = 32
target_size = (224, 224)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='categorical'   # keeps one-hot labels for categorical_crossentropy
)

validation_generator = val_datagen.flow_from_directory(
    validation_dir,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False    # IMPORTANT for reproducible evaluation / visualization
)

# ---------- Build model ----------
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False   # freeze base

x = GlobalAveragePooling2D()(base_model.output)   # much better than Flatten()
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(len(train_generator.class_indices), activation='softmax')(x)  # supports any number of classes

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ---------- Callbacks ----------
callbacks = [
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1),
    ModelCheckpoint('best_resnet50_catdog.h5', monitor='val_loss', save_best_only=True, verbose=1)
]

# ---------- Train ----------
epochs = 8   # start small; increase if needed
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=validation_generator,
    callbacks=callbacks,
    verbose=1
)

# ---------- Evaluate ----------
val_loss, val_acc = model.evaluate(validation_generator, verbose=1)
print(f"\nValidation Accuracy: {val_acc*100:.2f}%    Validation Loss: {val_loss:.4f}")

# ---------- Plot training history ----------
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history.get('accuracy', []), label='train_accuracy')
plt.plot(history.history.get('val_accuracy', []), label='val_accuracy')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history.get('loss', []), label='train_loss')
plt.plot(history.history.get('val_loss', []), label='val_loss')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

# ---------- Helper: mapping indices -> class names safely ----------
idx_to_class = {v: k for k, v in train_generator.class_indices.items()}

# ---------- Predict and display a few images from validation ----------
# NOTE: validation_generator yields preprocessed images (preprocess_input).
# For display, reverse the ResNet50 preprocessing (approximate) to get RGB in [0,1].
def deprocess_resnet_input(x):
    # x: preprocessed by resnet50.preprocess_input (caffe mode)
    x = x.copy().astype(np.float32)
    # Add ImageNet mean values (these were subtracted in preprocess_input)
    # Order used in preprocess_input for ResNet50: B, G, R after channel reversal
    # So reversal first: add means to channels in current order (B,G,R), then convert to RGB
    x[..., 0] += 103.939
    x[..., 1] += 116.779
    x[..., 2] += 123.68
    # Convert BGR -> RGB
    x = x[..., ::-1]
    # scale to [0,1] for imshow (approx)
    x = np.clip(x / 255.0, 0.0, 1.0)
    return x

# Get one batch from validation
images_batch, labels_batch = next(iter(validation_generator))
preds = model.predict(images_batch)
predicted_indices = np.argmax(preds, axis=1)
true_indices = np.argmax(labels_batch, axis=1)

# Show first 10 images from that batch
plt.figure(figsize=(10,12))
for i in range(min(10, images_batch.shape[0])):
    plt.subplot(5,2,i+1)
    img_to_show = deprocess_resnet_input(images_batch[i])
    plt.imshow(img_to_show)
    plt.title(f"Pred: {idx_to_class[predicted_indices[i]]}\nTrue: {idx_to_class[true_indices[i]]}")
    plt.axis('off')
plt.tight_layout()
plt.show()

# ---------- Optional: Fine-tune top layers (uncomment to use) ----------
# # Unfreeze the top layers of base_model and train with a lower LR
# for layer in base_model.layers[-50:]:
#     layer.trainable = True
# model.compile(optimizer=Adam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
# history_fine = model.fit(train_generator, epochs=5, validation_data=validation_generator, callbacks=callbacks)
