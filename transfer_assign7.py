# | 7. Transfer Learning with a Pretrained CNN |
# | a. Load a pretrained model (e.g., ResNet50 or VGG16). |
# | b. Fine-tune it on a small custom dataset (e.g., cats vs dogs). |
# | c. Freeze layers and experiment with performance. |

import numpy as np 
import matplotlib.pyplot as plt 
import tensorflow as tf 
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Flatten,Conv2D,MaxPooling2D,Dropout
from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator 
from tensorflow.keras.models import Model 

train_dir="cat_dog_dataset/train"
validation_dir="cat_dog_dataset/test"

train_datagen=ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
validation_datagen=ImageDataGenerator(rescale=1./255)

train_generator=train_datagen.flow_from_directory(
    train_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)
validation_generator=validation_datagen.flow_from_directory(
    validation_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

base_model=ResNet50(weights='imagenet',include_top=False,input_shape=(224,224,3))

for layer in base_model.layers:
    layer.trainable=False 

x=Flatten()(base_model.output)
x=Dense(128,activation='relu')(x)
x=Dropout(0.5)(x)
output=Dense(2,activation='softmax')(x)

model=Model(inputs=base_model.input,outputs=output)

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary() 

history=model.fit(
    train_generator,
    epochs=5,
    validation_data=validation_generator,
    verbose=1
)

loss,acc=model.evaluate(validation_generator)
print(f"\nValidation Accuracy: {acc*100:.2f} %")

plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train_accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.show()

import numpy as np
import matplotlib.pyplot as plt


class_names = list(train_generator.class_indices.keys())


images, labels = next(iter(validation_generator))


predictions = model.predict(images)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = np.argmax(labels, axis=1)

plt.figure(figsize=(12, 12))
for i in range(10):
    plt.subplot(5, 2, i + 1)
    plt.imshow(images[i])
    plt.title(f"Predicted: {class_names[predicted_classes[i]]}\nTrue: {class_names[true_classes[i]]}")
    plt.axis('off')

plt.tight_layout()
plt.show()
