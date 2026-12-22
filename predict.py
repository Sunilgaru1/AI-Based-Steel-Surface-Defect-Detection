from pathlib import Path
import argparse
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras

MODEL_PATH = Path("artifacts/steel_defect_cnn.keras")
LABELS_PATH = Path("artifacts/class_names.json")
IMG_SIZE = (224, 224)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to a steel surface image")
    args = parser.parse_args()

    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise FileNotFoundError("Train the model first using: python train.py")

    model = keras.models.load_model(MODEL_PATH)
    class_names = json.loads(LABELS_PATH.read_text())

    image = keras.utils.load_img(args.image, target_size=IMG_SIZE)
    array = keras.utils.img_to_array(image)
    array = np.expand_dims(array, axis=0)

    probabilities = model.predict(array, verbose=0)[0]
    order = np.argsort(probabilities)[::-1]

    print("\nPredictions:")
    for idx in order[:3]:
        print(f"{class_names[idx]}: {probabilities[idx] * 100:.2f}%")

if __name__ == "__main__":
    main()
