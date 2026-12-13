# Crop and Plant Disease Detector

A PlantVillage classifier using MobileNetV2 transfer learning, TensorFlow, and Streamlit.

## Setup

Use Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train

From the project directory:

```powershell
python train.py
```

Training uses the local `plantvillage dataset/color` directory by default. It:

- creates a 70/15/15 train-validation-test split
- trains a classification head with frozen MobileNetV2
- fine-tunes the top 40 MobileNetV2 layers
- applies image augmentation
- prints test accuracy and a confusion matrix
- saves `model/plant_disease.keras`
- exports `model/plant_disease.tflite`
- writes `model/class_names.json` and `model/confusion_matrix.csv`

Useful options include `--batch-size`, `--head-epochs`, `--fine-tune-epochs`, `--image-size`, and `--data-dir`.

## Run

```powershell
streamlit run app.py
```

Upload a leaf image to see the predicted PlantVillage disease and confidence.

## Train on Kaggle with T4 GPUs

The Kaggle notebook is maintained in this GitHub repository, so it can be imported
without repeatedly uploading the local `.ipynb` file:

1. Open Kaggle Notebook Editor.
2. Select **File > Import Notebook**.
3. Open the **GitHub** tab.
4. Enter `https://github.com/pundirarjun/Crop-or-plant-disease-detector`.
5. Select `kaggle_training.ipynb`.
6. Attach the PlantVillage Dataset through Kaggle's **Add Input** panel.
7. Enable GPU T4 x2 and run all cells.

After pushing an updated notebook here, import it again from GitHub or
download/pull the latest file in Kaggle. Dataset files are intentionally excluded
from GitHub and must be attached separately in Kaggle.

Use [kaggle_training.ipynb](kaggle_training.ipynb) instead of local CPU training:

1. Upload the `plantvillage dataset/color` folder as a Kaggle Dataset.
2. Create a Kaggle notebook and upload `kaggle_training.ipynb`.
3. Add the uploaded PlantVillage dataset to the notebook.
4. Enable GPU accelerator, T4 x2 if available, and run all cells.
5. Download `plant_disease_model.zip` from `/kaggle/working`.
6. Extract the zip and copy `plant_disease.tflite` and `class_names.json` into this project's `model/` directory.
7. Run `streamlit run app.py`.

The notebook defaults to 32-image batches, bounded shuffle and prefetch, float32
export-compatible model weights, GPU memory growth, and one T4 for a stable first
run. It does not cache the full dataset to
`/kaggle/working`, avoiding Kaggle's disk-full error while keeping RAM bounded. After confirming that run succeeds,
set `USE_MULTI_GPU = True` in the notebook to try both T4 GPUs.
