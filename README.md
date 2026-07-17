# Brain Tumor Detection System (Machine Learning)

A complete, end-to-end deep learning pipeline that classifies brain MRI
scans as **tumor** or **no tumor** using a Convolutional Neural Network
(CNN), with an optional VGG16 transfer-learning variant, Grad-CAM
interpretability, and a Streamlit demo app.

> ⚠️ **Disclaimer**: This project is for educational/research purposes
> only. It is not a certified medical device and must never be used for
> real clinical diagnosis without proper validation and regulatory approval.

## 1. Project Structure

```
brain_tumor_detection/
├── data_preprocessing.py   # Loading, cropping, resizing, splitting the dataset
├── model.py                 # CNN + transfer-learning (VGG16) architectures
├── train.py                  # Training loop with augmentation & callbacks
├── evaluate.py                # Confusion matrix, ROC-AUC, classification report
├── predict.py                  # Single-image inference + Grad-CAM
├── app.py                       # Streamlit web app
├── requirements.txt
└── README.md
```

## 2. Dataset

This pipeline expects a binary dataset with two folders:

```
dataset/
├── yes/   # MRI images that contain a tumor
└── no/    # MRI images that do not contain a tumor
```

A commonly used public dataset with this exact structure is the
**"Brain MRI Images for Brain Tumor Detection"** dataset on Kaggle
(search for it there — a few hundred labeled images, good for
prototyping). For a larger, multi-class dataset (glioma / meningioma /
pituitary / no tumor), search Kaggle for **"Brain Tumor MRI Dataset"**
— use `load_multiclass_data()` in `data_preprocessing.py` for that case,
and set `num_classes` accordingly in `model.py`.

Download your chosen dataset and place it as `dataset/yes` and
`dataset/no` relative to this project folder (or pass a custom path
with `--data_dir`).

## 3. Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 4. How It Works

### Preprocessing (`data_preprocessing.py`)
- Reads each image with OpenCV.
- **Crops to the brain region** — thresholds the scan, finds the largest
  contour (the skull/brain outline), and crops out black borders. This
  is a standard trick that removes irrelevant background and helps the
  CNN focus on brain tissue.
- Resizes to 128×128 and normalizes pixel values to [0, 1].
- Splits into train / validation / test sets (70% / 15% / 15% by default),
  stratified so tumor/no-tumor ratios stay consistent across splits.

### Model (`model.py`)
Two options:
1. **Custom CNN** — 4 convolutional blocks (Conv2D → BatchNorm → ReLU →
   MaxPool) with increasing filter depth (32→64→128→256), followed by
   global average pooling and a dense classifier head with dropout
   (0.5) for regularization. Good when training from scratch on a
   moderate dataset size.
2. **VGG16 Transfer Learning** — uses ImageNet-pretrained VGG16 as a
   frozen feature extractor with a custom head on top. Typically reaches
   higher accuracy faster since it leverages features learned from
   millions of natural images. You can later unfreeze the top layers
   (`fine_tune_at` parameter) for fine-tuning.

Both compile with the Adam optimizer and binary cross-entropy loss
(since this is a binary classification problem).

### Training (`train.py`)
- Applies light data augmentation (rotation, shift, shear, zoom,
  horizontal flip) — this matters a lot for medical imaging datasets,
  which are often small, since it artificially expands your training
  data and reduces overfitting.
- Uses three callbacks:
  - `ModelCheckpoint` — saves the best model by validation accuracy.
  - `EarlyStopping` — stops training if validation loss stops improving
    (patience = 8 epochs), and restores the best weights.
  - `ReduceLROnPlateau` — halves the learning rate if validation loss
    plateaus, helping the model converge more precisely.
- Saves accuracy/loss curves to `training_history.png`.

Run it:
```bash
python train.py --data_dir dataset --model_type custom --epochs 30
# or, for transfer learning:
python train.py --data_dir dataset --model_type transfer --epochs 20
```

### Evaluation (`evaluate.py`)
Loads the held-out test set and reports:
- Precision, recall, F1-score per class
- Confusion matrix (saved as `confusion_matrix.png`)
- ROC curve and AUC score (saved as `roc_curve.png`)

```bash
python evaluate.py --model models/best_model.keras
```

### Prediction (`predict.py`)
Runs inference on a single new MRI image, and can generate a **Grad-CAM**
heatmap — a visual explanation showing which pixels most influenced the
model's decision. This kind of interpretability is important in medical
ML: a clinician (or you, during debugging) can sanity-check that the
model is actually looking at the tumor region and not some unrelated
artifact.

```bash
python predict.py --image sample_scan.jpg --model models/best_model.keras --gradcam
```

### Web App (`app.py`)
A minimal Streamlit interface to upload a scan and see the prediction +
Grad-CAM overlay in the browser:

```bash
streamlit run app.py
```

## 5. Expected Performance

On the small Kaggle binary dataset (~250 images), a well-trained custom
CNN typically reaches ~90-95% validation accuracy, and VGG16 transfer
learning often reaches slightly higher with less training time — but
results vary with dataset size/quality, so always validate on your own
held-out test set rather than trusting a single number.

## 6. Extending This Project

- **Multi-class tumor typing**: switch to `load_multiclass_data()` and
  set `num_classes=4` (or however many classes) in `model.py` — the
  code already handles the softmax/sparse-categorical-crossentropy path.
- **3D MRI volumes**: this pipeline works on 2D slices; for full 3D
  volumetric MRI (NIfTI format), you'd swap in a 3D CNN and a library
  like `nibabel` for loading.
- **Segmentation instead of classification**: if you want to outline
  *where* the tumor is (not just detect its presence), that's a
  different task (e.g., U-Net for pixel-level segmentation) — happy to
  provide that architecture too if useful.

## 7. Key ML Concepts Used

| Concept | Why it's used here |
|---|---|
| CNN | Extracts spatial features (edges, textures, shapes) from MRI images |
| Data augmentation | Reduces overfitting on a small medical dataset |
| Transfer learning | Reuses ImageNet features to boost accuracy with less data |
| Batch normalization | Stabilizes and speeds up training |
| Dropout | Regularization to prevent overfitting |
| Early stopping | Prevents overfitting by halting when validation loss stalls |
| Grad-CAM | Model interpretability — visualizes what the CNN "looked at" |
| Stratified train/val/test split | Keeps class balance consistent across splits |
