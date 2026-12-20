# Cell Image Classification with Grad-CAM (BloodMNIST)

## Goal
Fine-tune a pretrained ResNet18 model on the public BloodMNIST benchmark to classify microscopic blood cell images across 8 categories, and use Grad-CAM to inspect whether the model relies on relevant cellular morphology or background artifacts.

## Dataset
This project uses **BloodMNIST** from the public [MedMNIST v2 benchmark](https://medmnist.com/), consisting of 128×128 RGB microscopic images of blood cells split into train, validation, and test sets across 8 classes (basophil, eosinophil, erythroblast, immature granulocytes, lymphocyte, monocyte, neutrophil, and platelet).

## Method
- **Model:** ResNet18 pretrained on ImageNet (`IMAGENET1K_V1`), final fully connected layer replaced for 8-class output.
- **Training setup:** `CrossEntropyLoss`, Adam optimizer (`lr=1e-3`), batch size `64`, trained for `5` epochs on Google Colab `T4 GPU`.
- **Explainability:** Grad-CAM targeting `model.layer4[-1]` applied to both correct and misclassified test images.

## Results
| Model | Image Size | Epochs | Optimizer & LR | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| ResNet18 (fine-tuned) | 128×128 | 5 | Adam (1e-3) | 93.16% |

![Confusion Matrix](confusion_matrix.png)

## Grad-CAM Analysis
### Correct Predictions
![Grad-CAM Correct](gradcam_correct.png)

### Misclassified Predictions
![Grad-CAM Wrong](gradcam_wrong.png)

**Observations:**
On the misclassified examples, ResNet18 consistently focused on the primary white blood cell rather than empty background regions, indicating it learned to locate cells properly. All three displayed errors were predicted as **monocytes**, with true labels being **neutrophils** and **immature granulocytes**—classes that share similar large, curved or multi-lobed purple nuclei at 128×128 resolution. In two of the wrong predictions, the Grad-CAM activation also drifted slightly toward the edges and neighboring red blood cells, suggesting that crowded cell boundaries or background artifacts may occasionally confuse the classifier.

## Limitations
- **Small image resolution:** Images are 128×128 pixels, which loses fine subcellular texture available in full-resolution clinical microscopy.
- **Single benchmark dataset:** Results are measured solely on BloodMNIST, a curated public benchmark; performance may not generalize to images from different microscopes, staining protocols, or patient populations.
- **Explainability limits:** Grad-CAM produces coarse spatial heatmaps from the final convolutional layer and highlights *where* the model looks, not necessarily *why* it chose one class over another.

## How to Run
1. Open `bloodmnist_gradcam.ipynb` in Google Colab (select a **T4 GPU** runtime).
2. Install dependencies: `pip install medmnist grad-cam scikit-learn seaborn`
3. Run all cells from top to bottom.
