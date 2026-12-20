# Student Name: شهد اكرم فؤاد رجب عبدالمعطى القاضى
# Seat Number: 6116

# Project: Estimation of Obesity Levels
# # ==============================================================================

# Step 1: Import Libraries, Set Seed & Configure Paths
# ==============================================================================
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import keras
from keras.models import Sequential
from keras.layers import Dense, Input, Dropout
from keras.callbacks import ModelCheckpoint

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# Fix random seed so results stay reproducible every time we run
seed = 42
np.random.seed(seed)
keras.utils.set_random_seed(seed)

# Paths (matches project folder structure; also works if CSV is in the same folder)
if os.path.exists("../dataset/ObesityDataSet_raw_and_data_sinthetic.csv"):
    DATA_PATH = "../dataset/ObesityDataSet_raw_and_data_sinthetic.csv"
    MODELS_DIR, RESULTS_DIR = "../models", "../results"
elif os.path.exists("dataset/ObesityDataSet_raw_and_data_sinthetic.csv"):
    DATA_PATH = "dataset/ObesityDataSet_raw_and_data_sinthetic.csv"
    MODELS_DIR, RESULTS_DIR = "models", "results"
else:
    DATA_PATH = "ObesityDataSet_raw_and_data_sinthetic.csv"
    MODELS_DIR, RESULTS_DIR = "models", "results"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("Libraries loaded successfully! Dataset path:", DATA_PATH)

# ==============================================================================
# Step 2: Load & Explore the Dataset
# ==============================================================================
df = pd.read_csv(DATA_PATH)

print("Dataset shape (rows, columns):", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("\nFirst 5 rows:")
print(df.head())

print("\nTarget class distribution (NObeyesdad):")
print(df["NObeyesdad"].value_counts())

# Save class distribution chart
plt.figure(figsize=(10, 4))
df["NObeyesdad"].value_counts().plot(kind="bar", color="#4C72B0", edgecolor="black")
plt.title("Distribution of Obesity Levels (NObeyesdad)")
plt.xlabel("Obesity Class")
plt.ylabel("Count")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "class_distribution.png"), dpi=150)
plt.show()

# ==============================================================================
# Step 3: Data Cleaning & Preprocessing
# ==============================================================================
# 3.1 Remove duplicate rows to prevent data leakage between train and test sets
df_clean = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df_clean.shape)

# 3.2 Separate features (X) and target column (y)
X_raw = df_clean.drop(columns=["NObeyesdad"])
y_raw = df_clean["NObeyesdad"]

# 3.3 One-Hot Encoding for categorical features (converts text columns to 0/1 numbers)
X_encoded = pd.get_dummies(X_raw, dtype=float)
print("Input features after One-Hot Encoding:", X_encoded.shape[1])

# 3.4 Encode target labels: text -> integers (0..6) -> One-Hot vectors
encoder = LabelEncoder()
y_int = encoder.fit_transform(y_raw)
class_names = encoder.classes_
num_classes = len(class_names)
print("Classes:", list(class_names))
print("Example:", y_raw.iloc[0], "->", y_int[0], "->", keras.utils.to_categorical(y_int[0], num_classes=num_classes))

# 3.5 Split data into Train (80%) and Test (20%) keeping class balance (stratify)
X_train_raw, X_test_raw, y_train_int, y_test_int = train_test_split(
    X_encoded.values, y_int, test_size=0.2, random_state=seed, stratify=y_int
)

# 3.6 Standardization: fit ONLY on X_train to avoid data leakage
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# Save scaler and label encoder for future predictions
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
joblib.dump(encoder, os.path.join(MODELS_DIR, "encoder.pkl"))

# Convert integer target labels to One-Hot vectors for categorical_crossentropy
y_train_cat = keras.utils.to_categorical(y_train_int, num_classes=num_classes)
y_test_cat = keras.utils.to_categorical(y_test_int, num_classes=num_classes)

print("X_train:", X_train.shape, "| X_test:", X_test.shape)
print("y_train_cat:", y_train_cat.shape, "| y_test_cat:", y_test_cat.shape)

# ==============================================================================
# Step 4: Build & Compile the Neural Network (MLP)
# ==============================================================================
def create_model(input_dim, num_classes):
    model = Sequential()
    # Input layer: 31 encoded features
    model.add(Input(shape=(input_dim,)))
    # Hidden Layer 1: 64 neurons, ReLU activation + Dropout (20%) to reduce overfitting
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.2))
    # Hidden Layer 2: 32 neurons, ReLU activation + Dropout (20%)
    model.add(Dense(32, activation="relu"))
    model.add(Dropout(0.2))
    # Output Layer: 7 neurons with Softmax (outputs probabilities that sum to 1)
    model.add(Dense(num_classes, activation="softmax"))
    # Compile: categorical_crossentropy for multiclass, Adam optimizer, track accuracy
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )
    return model

input_dim = X_train.shape[1]
model = create_model(input_dim, num_classes)
model.summary()

# ==============================================================================
# Step 5: Train the Model with Validation Split & ModelCheckpoint
# ==============================================================================
checkpoint_path = os.path.join(MODELS_DIR, "best_obesity_weights.weights.h5")
checkpoint = ModelCheckpoint(
    checkpoint_path,
    monitor="val_accuracy",
    save_best_only=True,
    save_weights_only=True,
    mode="max",
    verbose=0
)

history = model.fit(
    X_train,
    y_train_cat,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[checkpoint],
    verbose=1
)

# Load the best weights saved during training
model.load_weights(checkpoint_path)
print("\nLoaded best weights from:", checkpoint_path)

# ==============================================================================
# Step 6: Plot & Save Accuracy and Loss Curves
# ==============================================================================
# Save Accuracy plot
plt.figure(figsize=(7, 4))
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "accuracy.png"), dpi=150)
plt.show()

# Save Loss plot
plt.figure(figsize=(7, 4))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(loc="upper right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "loss.png"), dpi=150)
plt.show()

# ==============================================================================
# Step 7: Evaluate on Test Set & Save Evaluation Report
# ==============================================================================
test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_acc * 100:.2f}%")

# Predict class probabilities and choose the highest probability index (argmax)
y_pred_probs = model.predict(X_test, verbose=0)
y_pred_int = np.argmax(y_pred_probs, axis=1)

report_text = classification_report(y_test_int, y_pred_int, target_names=class_names)
print("\nClassification Report:")
print(report_text)

# Save evaluation report to results/evaluation.txt
eval_path = os.path.join(RESULTS_DIR, "evaluation.txt")
with open(eval_path, "w", encoding="utf-8") as f:
    f.write("Name: شهد اكرم فؤاد (Shahd Akram Fouad) | Seat Number: 6116\n")
    f.write(f"Test Loss:     {test_loss:.4f}\n")
    f.write(f"Test Accuracy: {test_acc * 100:.2f}%\n\n")
    f.write("Classification Report:\n")
    f.write(report_text)
print("Saved evaluation report to:", eval_path)

# Plot and save Confusion Matrix
cm = confusion_matrix(y_test_int, y_pred_int)
fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=35, colorbar=False)
plt.title("Confusion Matrix — Obesity Levels (Test Set)")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
plt.show()

# ==============================================================================
# Step 8: 5-Fold Stratified Cross-Validation (Check Model Stability)
# ==============================================================================
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
cv_scores = []

X_all = X_encoded.values
for fold, (train_idx, val_idx) in enumerate(kfold.split(X_all, y_int), start=1):
    # Scale inside each fold to prevent data leakage
    fold_scaler = StandardScaler()
    X_tr = fold_scaler.fit_transform(X_all[train_idx])
    X_va = fold_scaler.transform(X_all[val_idx])

    y_tr = keras.utils.to_categorical(y_int[train_idx], num_classes=num_classes)
    y_va = keras.utils.to_categorical(y_int[val_idx], num_classes=num_classes)

    cv_model = create_model(input_dim, num_classes)
    cv_model.fit(X_tr, y_tr, epochs=60, batch_size=32, verbose=0)
    _, acc = cv_model.evaluate(X_va, y_va, verbose=0)
    cv_scores.append(acc * 100)
    print(f"Fold {fold}: Accuracy = {acc * 100:.2f}%")

print(f"\n5-Fold CV Mean Accuracy: {np.mean(cv_scores):.2f}% (+/- {np.std(cv_scores):.2f}%)")

# ==============================================================================
# Step 9: Save Full Model & Predict on Sample Records
# ==============================================================================
model_save_path = os.path.join(MODELS_DIR, "6116_obesity_model.keras")
model.save(model_save_path)
print("Saved trained model to:", model_save_path)

print("\nSample predictions from Test Set (first 5 samples):")
for i in range(5):
    sample = X_test[i:i+1]
    probs = model.predict(sample, verbose=0)[0]
    pred_idx = np.argmax(probs)
    actual_label = class_names[y_test_int[i]]
    pred_label = class_names[pred_idx]
    confidence = probs[pred_idx] * 100
    print(f"  Sample {i+1}: Actual = {actual_label:<20} | Predicted = {pred_label:<20} ({confidence:.1f}%)")
