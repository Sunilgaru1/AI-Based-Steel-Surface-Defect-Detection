<<<<<<< HEAD
# AI-Based Steel Surface Defect Detection

A baseline image-classification project using a convolutional neural network
(CNN). It predicts which defect category an image belongs to.

## Dataset
Use a labelled steel surface defect dataset such as NEU-DET. Download it from
a legitimate dataset source and check its licence/usage terms. Arrange images
into class-specific folders:

```text
data/
  train/
    defect_class_1/
    defect_class_2/
    defect_class_3/
  test/
    defect_class_1/
    defect_class_2/
    defect_class_3/
```

You can use all six NEU-DET categories if your dataset contains them:
crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches.

The folder names are automatically used as labels.

## Install
```bash
pip install -r requirements.txt
```

## Train
```bash
python train.py
```

## Predict one image
```bash
python predict.py path/to/steel_image.jpg
```

## What to report in a project
- Dataset source, number of images per class and train/validation/test split.
- Accuracy, precision, recall, F1-score and confusion matrix on a held-out test set.
- Examples of correct predictions and failure cases.
- Limitations: lighting, camera angle, image resolution, class imbalance and
  differences between laboratory images and real production-line images.

Do not report accuracy until you have actually trained and evaluated the model.
This baseline is image classification, not pixel-level defect segmentation or
industrial-grade inspection.
=======
# AI-Based-Steel-Surface-Defect-Detection
CNN-based steel surface defect classification using TensorFlow and Keras.
>>>>>>> 103c53c1f1ce463308caba7b1c0f0466ef8a4b51
