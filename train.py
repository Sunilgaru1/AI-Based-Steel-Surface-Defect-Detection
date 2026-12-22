"""
CNN classifier for steel surface defect images.

Expected folder layout:
data/
  train/
    crazing/
    inclusion/
    patches/
    pitted_surface/
    rolled-in_scale/
    scratches/
  test/
    crazing/
    inclusion/
    patches/
    pitted_surface/
    rolled-in_scale/
    scratches/

Folder names become class labels. If your dataset uses different labels,
keep its own folder names; the model will read them automatically.
"""

from pathlib import Path
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
DATA_DIR = Path("data")
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
MODEL_DIR = Path("artifacts")
MODEL_DIR.mkdir(exist_ok=True)

if not TRAIN_DIR.exists():
    raise FileNotFoundError(
        "Training folder not found. Create data/train/<class_name>/ and add images."
    )

train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    validation_split=0.2,
    subset="training",
    seed=SEED,
)

val_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)

with open(MODEL_DIR / "class_names.json", "w") as f:
    json.dump(class_names, f, indent=2)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
], name="augmentation")

inputs = keras.Input(shape=(*IMG_SIZE, 3))
x = augmentation(inputs)
x = layers.Rescaling(1.0 / 255)(x)

for filters in [32, 64, 128, 256]:
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.35)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    ),
    keras.callbacks.ModelCheckpoint(
        MODEL_DIR / "steel_defect_cnn.keras",
        monitor="val_loss",
        save_best_only=True,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
    ),
]

model.summary()
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# Save final model as well; best checkpoint is saved separately above.
model.save(MODEL_DIR / "steel_defect_cnn_final.keras")

if TEST_DIR.exists():
    test_ds = keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )
    test_ds = test_ds.prefetch(AUTOTUNE)
    loss, accuracy = model.evaluate(test_ds)
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
else:
    print("No test folder found; skipped test-set evaluation.")

print("Training complete. Models and class_names.json are in artifacts/.")
