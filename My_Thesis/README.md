# Comparative Deep Learning Framework for Multi-Class Network Intrusion Detection Using Hybrid Feature Selection

MSc Data Science thesis, Liverpool John Moores University. Author: Sai Rushith Kaleru. Supervisor: Dr. Prakash Kene.

## What this repository contains

| Notebook | Step | Output |
|---|---|---|
| `01_Data_Understanding.ipynb` | Exploratory data analysis of NSL-KDD and CICIDS2017 | class distributions, data-quality checks |
| `02_Data_Preparation.ipynb` | Cleaning, label grouping, sampling, splitting, encoding and scaling | `processed/*_prepared.npz` |
| `03_Feature_Selection.ipynb` | Three-stage hybrid feature selection (mutual information → correlation → random forest) | selected feature lists |
| `04_Model_Training_Evaluation.ipynb` | DNN, CNN and LSTM on full and selected features (12 experiments) and evaluation | results tables, confusion matrices, comparison charts |

All notebooks are committed **with their outputs**.

## Datasets

- NSL-KDD (`KDDTrain+.txt`, `KDDTest+.txt`): https://doi.org/10.5281/zenodo.17424143
- CICIDS2017 (`MachineLearningCSV.zip`, original release): https://www.unb.ca/cic/datasets/ids-2017.html

The datasets are not stored in this repository. To run the notebooks, put the three files in a Google Drive folder named `Thesis` and run the notebooks in order (01 → 04) in Google Colab.

## Method in brief

1. **Preparation:** duplicates, missing/infinite values, constant and copied columns removed; NSL-KDD grouped into 5 classes, CICIDS2017 into 7 families; capped stratified sample of CICIDS2017; all encoders and scalers fitted on the training split only.
2. **Hybrid feature selection:** Stage 1 mutual information ≥ 0.01; Stage 2 Pearson |r| > 0.90 → keep the higher-MI feature; Stage 3 random forest ranking, smallest top-k within 0.005 of the best validation macro-F1.
3. **Models:** DNN, 1-D CNN and LSTM with identical training settings (Adam 0.001, batch 512, ≤ 30 epochs, early stopping, balanced class weights, seed 42).
4. **Evaluation:** accuracy, macro and weighted precision / recall / F1, one-vs-rest ROC-AUC, per-class recall, confusion matrices, training and inference time.

## Environment

Python 3, pandas, NumPy, scikit-learn, TensorFlow/Keras, Matplotlib (all available in Google Colab).
