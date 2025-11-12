import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import BernoulliNB
import joblib

# --- Directory setup ---
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# --- Load and clean dataset ---
def load_matrix():
    """
    Load the disease-symptom CSV file and prepare it for model training.
    Expects a 'Disease' or similar column, and all other columns as binary symptom indicators.
    """
    path = os.path.join(DATA_DIR, "Final_Augmented_dataset_Diseases_and_Symptoms.csv")

    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV file not found at {path}")

    print(f"📂 Loading dataset from: {path}")
    df = pd.read_csv(path)

    # --- Detect disease column automatically ---
    disease_col = None
    for c in df.columns:
        if str(c).strip().lower() in ["disease", "diseases", "disease name", "disease_name"]:
            disease_col = c
            break

    if not disease_col:
        raise ValueError("❌ Could not find a column containing disease names in the CSV file.")

    # Normalize and rename it to 'Disease'
    df.rename(columns={disease_col: "Disease"}, inplace=True)
    df["Disease"] = df["Disease"].astype(str).str.strip()

    # --- Identify symptom columns ---
    symptom_cols = [c for c in df.columns if c != "Disease"]
    if not symptom_cols:
        raise ValueError("❌ No symptom columns found in dataset.")

    # --- Convert symptom values to 0/1 numeric ---
    df[symptom_cols] = df[symptom_cols].apply(pd.to_numeric, errors="coerce").fillna(0).clip(0, 1)

    # Drop all-zero symptom columns
    col_sums = df[symptom_cols].sum(axis=0)
    keep = col_sums[col_sums > 0].index.tolist()
    dropped = sorted(set(symptom_cols) - set(keep))
    if dropped:
        print(f"⚠️ Dropping {len(dropped)} all-zero symptom columns.")
    symptom_cols = keep
    df = df[["Disease"] + symptom_cols]

    # Drop ultra-rare symptoms (appear in only 1 row)
    rare = df[symptom_cols].sum(axis=0)
    rare_keep = rare[rare >= 2].index.tolist()
    if len(rare_keep) < len(symptom_cols):
        print(f"⚠️ Dropping {len(symptom_cols) - len(rare_keep)} ultra-rare symptoms (freq < 2).")
        symptom_cols = rare_keep
        df = df[["Disease"] + symptom_cols]

    if df.empty:
        raise ValueError("❌ The dataset became empty after cleaning. Check CSV integrity.")

    print(f"✅ Loaded {len(df)} samples, {len(symptom_cols)} symptoms.")
    return df, symptom_cols


# --- Choose model type based on dataset size ---
def choose_model(X_bytes_estimate):
    """Prefer Naive Bayes if dataset is very large (memory-safe)."""
    THRESHOLD = 200 * 1024 * 1024  # 200 MB
    if X_bytes_estimate > THRESHOLD:
        return "nb"
    return "rf"


# --- Train and save model ---
def train():
    df, symptom_cols = load_matrix()
    X = df[symptom_cols].values.astype(np.float32)
    y_text = df["Disease"].values

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(y_text)

    # --- Split dataset ---
    unique, counts = np.unique(y, return_counts=True)
    min_class_count = counts.min()

    WANT_TEST = len(df) >= 10
    HAS_MIN_SAMPLES = min_class_count >= 2

    if WANT_TEST and HAS_MIN_SAMPLES:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        split_mode = "stratified"
    else:
        X_train, y_train = X, y
        X_test = y_test = None
        split_mode = "no_holdout"

    print(f"🔀 Split mode: {split_mode}")

    # --- Model selection ---
    X_bytes_estimate = X_train.nbytes * 3
    model_type = choose_model(X_bytes_estimate)
    if model_type == "nb":
        model = BernoulliNB()
        print("🧠 Using Bernoulli Naive Bayes (lightweight).")
    else:
        model = RandomForestClassifier(
            n_estimators=120,
            max_depth=20,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=42,
        )
        print("🌲 Using Random Forest Classifier.")

    # --- Train model ---
    print("🚀 Training model...")
    model.fit(X_train, y_train)
    print("✅ Model training complete.")

    # --- Evaluate model ---
    metrics = {}
    if X_test is not None:
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        rep = classification_report(
            y_test, y_pred, target_names=le.classes_, zero_division=0
        )
        metrics["accuracy"] = float(acc)
        metrics["report"] = rep
        print(f"📊 Accuracy: {acc:.4f}")
        print(rep)
    else:
        print("ℹ️ No holdout set used (trained on all data).")

    # --- Save model bundle ---
    artifact = {
        "model": model,
        "label_encoder": le,
        "symptom_cols": symptom_cols,
        "metrics": metrics,
        "split_mode": split_mode,
        "model_type": "BernoulliNB" if isinstance(model, BernoulliNB) else "RandomForest",
    }

    joblib.dump(artifact, os.path.join(MODEL_DIR, "model.pkl"))
    print(f"💾 Model saved successfully → {MODEL_DIR}/model.pkl")


# --- Run script ---
if __name__ == "__main__":
    train()
