# Facial Emotion Recognition with CNNs

Comparison of custom CNN architectures vs. Transfer Learning for facial emotion 
classification, developed as part of the Machine Learning course at OTH Regensburg.

## Overview

- **Dataset:** ~59,000 grayscale images (48×48px), 5 emotion classes: 
  Angry, Fear, Happy, Sad, Surprise
  ([Human Face Emotions – Kaggle](https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions))
- **Approach:** Three models compared — custom CNN baseline, 
  EfficientNetB0, and EfficientNetB5 (Transfer Learning)
- **Key challenge:** Improving performance on the underrepresented 
  and visually ambiguous *Fear* class

## Results

**Custom CNN (Baseline)**
- Validation Accuracy: 71% | Macro F1: 0.67 | Fear F1: 0.43

**EfficientNetB0 (Transfer Learning)**
- Validation Accuracy: 82% | Macro F1: 0.80 | Fear F1: 0.65

**EfficientNetB5 (Transfer Learning)**
- Validation Accuracy: 94% | Macro F1: 0.93 | Fear F1: 0.89

## Methods

- Data augmentation (rotation, flipping, zoom, brightness)
- Class weights to address class imbalance
- Transfer Learning with frozen base → gradual unfreezing (fine-tuning)
- EarlyStopping, ReduceLROnPlateau, ModelCheckpoint callbacks

## Tech Stack

Python, TensorFlow/Keras, NumPy, Matplotlib, scikit-learn
