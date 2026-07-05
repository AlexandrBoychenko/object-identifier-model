import tensorflow as tf
from tensorflow.keras import layers
import json
import os

IMG_SIZE = 224
BATCH_SIZE = 4

# load annotations
with open("dataset/annotations.json") as f:
    annotations = json.load(f)

def generator():
    for item in annotations:
        yield item

def parse_item(item):
    img = tf.io.read_file(item["image"])
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.cast(img, tf.float32) / 255.0

    bbox = tf.convert_to_tensor(item["bbox"], dtype=tf.float32)
    label = tf.convert_to_tensor(item["class"], dtype=tf.int32)

    return img, {"bbox": bbox, "class": label}

dataset = tf.data.Dataset.from_generator(
    generator,
    output_signature={
        "image": tf.TensorSpec(shape=(), dtype=tf.string),
        "bbox": tf.TensorSpec(shape=(4,), dtype=tf.float32),
        "class": tf.TensorSpec(shape=(), dtype=tf.int32),
    }
)

dataset = dataset.map(parse_item)
dataset = dataset.batch(BATCH_SIZE)

# 🧠 Model
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

x = layers.Conv2D(16, 3, activation='relu')(inputs)
x = layers.MaxPooling2D()(x)

x = layers.Conv2D(32, 3, activation='relu')(x)
x = layers.MaxPooling2D()(x)

x = layers.Conv2D(64, 3, activation='relu')(x)
x = layers.MaxPooling2D()(x)

x = layers.Flatten()(x)
x = layers.Dense(64, activation='relu')(x)

# 🔲 BBOX HEAD
bbox_output = layers.Dense(4, activation='sigmoid', name="bbox")(x)

# 🏷️ CLASS HEAD
class_output = layers.Dense(2, activation='softmax', name="class")(x)

model = tf.keras.Model(inputs=inputs, outputs=[bbox_output, class_output])

# ⚙️ Compile
model.compile(
    optimizer='adam',
    loss={
        "bbox": "mse",  # regression loss
        "class": "sparse_categorical_crossentropy"
    },
    metrics={
        "class": "accuracy"
    }
)

model.summary()

# 🚀 Train
model.fit(dataset, epochs=20)

# 💾 Save
model.save("ship_tank_bbox_model")