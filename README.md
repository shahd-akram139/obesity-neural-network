# Student Name: شهد اكرم فؤاد رجب عبدالمعطى القاضى

## Estimation of Obesity Levels Using Neural Networks 

This project classifies individuals into **7 obesity levels** (`NObeyesdad`) based on their eating habits and physical condition using a **Multilayer Perceptron (MLP)** built with Keras and TensorFlow.

- **Dataset Source:** [UCI Machine Learning Repository — Dataset #544](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition)
- **Records:** 2,111 rows (2,087 after removing 24 exact duplicates)
- **Features:** 16 features (8 numerical + 8 categorical → 31 features after One-Hot Encoding)
- **Missing Values:** 0
- **Task Type:** Multiclass Classification (7 classes)

## Folder Structure

Neural_Network_Project/
├── .venv/                  # Virtual environment (created locally in VS Code)
├── dataset/
│   └── ObesityDataSet_raw_and_data_sinthetic.csv
├── models/                 # Created automatically when running the code
│   ├── 6116_obesity_model.keras
│   ├── best_obesity_weights.weights.h5
│   ├── scaler.pkl
│   └── encoder.pkl
├── notebooks/
│   ├── 6116.ipynb          # Jupyter Notebook (Anaconda / VS Code)
│   └── 6116.py             # Python script backup (same code)
├── results/                # Created automatically when running the code
│   ├── class_distribution.png
│   ├── accuracy.png
│   ├── loss.png
│   ├── confusion_matrix.png
│   └── evaluation.txt
├── README.md
└── requirements.txt

## How to Run

### 1. Install Required Packages
pip install -r requirements.txt

### 2. Run in Jupyter / VS Code (Recommended)
Open `notebooks/6116.ipynb`, select your `.venv` (or Anaconda) Python kernel, and click **Run All**.

### 3. Run as Python Script (Backup)
cd notebooks
python 6116.py

All charts (`accuracy.png`, `loss.png`, `confusion_matrix.png`, `class_distribution.png`) and metrics (`evaluation.txt`) will be saved inside `results/`, and the trained model, scaler, and encoder will be saved inside `models/`.
