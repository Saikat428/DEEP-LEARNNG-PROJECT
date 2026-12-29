# Bone Fracture Detection from X-ray Images

**Deep learning research project comparing a custom CNN with six transfer-learning architectures for binary bone fracture classification.**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-metrics-F7931E?logo=scikitlearn&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-GPU-F9AB00?logo=googlecolab&logoColor=white)

---

## Overview

Missed or delayed fracture diagnosis is a common problem in emergency care, where X-rays are often read under time pressure. This project explores how well convolutional neural networks can separate **fracture** from **non-fracture** X-ray images, and which architecture gives the best balance of accuracy and reliability.

Seven models were trained and evaluated on the same data split and the same evaluation pipeline, so their results can be compared directly.

## Dataset

| Split | Images |
|---|---|
| Train | 6,654 |
| Validation | 946 |
| Test | 1,893 |
| **Total** | **9,493** |

- **Classes:** `fracture`, `non fracture` (balanced: 968 / 925 in the test set)
- **Input size:** 224 × 224 RGB
- **Preprocessing:** rescaling and on-the-fly augmentation with Keras `ImageDataGenerator`

> The dataset is not included in this repository because of its size. The notebooks expect a `train / val / test` folder structure with one sub-folder per class.

## Results

Test-set results reported by each notebook:

| Model | Test accuracy | ROC AUC | Notes |
|---|---|---|---|
| **DenseNet201** | **99.47%** | **0.9999** | Best overall; precision and recall 0.99–1.00 for both classes |
| InceptionV3 | 98.94% | 0.9995 | Precision, recall and F1 of 0.99 for both classes |
| VGG16 | 98.40% | – | 14.8M parameters, 30 epochs |
| Custom CNN | 97.78% | – | Built from scratch with L2 regularisation; F1 of 0.98 for both classes |
| ResNet50 | 64.45% | – | Did not converge well with this setup |
| MobileNetV3Small | 59.38% | – | Did not converge well with this setup |
| EfficientNetB0 | 51.14% | – | Predicted a single class; needs further tuning |

**Key finding:** densely connected (DenseNet201) and multi-scale (InceptionV3) architectures transferred best to X-ray images, reaching near-perfect separation. A well-regularised custom CNN came within 2 percentage points of them at a fraction of the size. ResNet50, MobileNetV3Small and EfficientNetB0 underperformed with the shared training setup and would need architecture-specific preprocessing and fine-tuning.

## Approach

1. **Data pipeline:** directory-based loading, normalisation and augmentation with `ImageDataGenerator`, batch size 32.
2. **Models:** a custom CNN (stacked `Conv2D` blocks, dense layers with L2 regularisation, sigmoid output), plus ImageNet-pretrained backbones with a new classification head.
3. **Training:** binary cross-entropy loss, GPU training on Google Colab, with training history saved for plotting.
4. **Evaluation:** test accuracy and loss, classification report, confusion matrix, ROC curve and AUC, plus single-image inference.

## Repository structure

| Notebook | Model |
|---|---|
| `Custom_CNN.ipynb` | Custom convolutional network |
| `DenseNet201 (2).ipynb` | DenseNet201 transfer learning |
| `InceptionV3 (2).ipynb` | InceptionV3 transfer learning |
| `VGG16.ipynb` | VGG16 transfer learning |
| `ResNet50.ipynb` | ResNet50 transfer learning |
| `MobileNetV3Small (1).ipynb` | MobileNetV3Small transfer learning |
| `EfficientNetB0 (1).ipynb` | EfficientNetB0 transfer learning |

## How to run

1. Open a notebook in [Google Colab](https://colab.research.google.com/) and select a GPU runtime.
2. Upload the dataset to Google Drive in a `train / val / test` structure.
3. Update the dataset paths in the first cells.
4. Run all cells to train, evaluate and plot the results.

## Tech stack

Python · TensorFlow / Keras · NumPy · pandas · scikit-learn · Matplotlib · Google Colab (GPU)

## Disclaimer

This is an academic research project. The models are not validated for clinical use and must not be used for medical diagnosis.

## Author

**Saikat Sarkar** · B.Sc. in Computer Science & Engineering, Daffodil International University

[Portfolio](https://saikat428.github.io) · [LinkedIn](https://www.linkedin.com/in/saikat28/) · [GitHub](https://github.com/Saikat428)
