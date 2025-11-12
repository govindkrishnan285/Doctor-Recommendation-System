from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib, os, pandas as pd, numpy as np
from difflib import get_close_matches

app = Flask(__name__)
CORS(app)  # ✅ Enable CORS for frontend (localhost:3000)

# --- Directory setup ---
DATA_DIR = "data"
MODEL_DIR = "models"

# --- Load required data ---
df_map = pd.read_csv(f"{DATA_DIR}/disease_specialist_mapping_refined.csv")
df_doctors = pd.read_csv(f"{DATA_DIR}/doctor_names_expanded.csv")

# --- Load model bundle ---
bundle = joblib.load(f"{MODEL_DIR}/model.pkl")
MODEL = bundle["model"]
LE = bundle["label_encoder"]
SYMPTOMS = bundle["symptom_cols"]

# --- Helper function: Convert user symptoms into vector ---
def vectorize(sym_list):
    vec = np.zeros(len(SYMPTOMS))
    for s in sym_list:
        if s in SYMPTOMS:
            vec[SYMPTOMS.index(s)] = 1
        else:
            match = get_close_matches(s, SYMPTOMS, n=1, cutoff=0.8)
            if match:
                vec[SYMPTOMS.index(match[0])] = 1
    return vec.reshape(1, -1)


# --- API Route for doctor recommendation ---
@app.route("/recommend", methods=["POST"])
def recommend():
    try:
        data = request.get_json()
        user_sym = data.get("symptoms", [])

        if not user_sym:
            return jsonify({"error": "No symptoms provided"}), 400

        # Convert to lowercase and join for keyword detection
        joined_symptoms = " ".join(user_sym).lower()

        # --- Keyword-to-specialist map (smart matching) ---
        keyword_map = {
            "chest": ["Cardiologist", "Pulmonologist"],
            "heart": ["Cardiologist"],
            "breath": ["Pulmonologist"],
            "cough": ["Pulmonologist"],
            "asthma": ["Pulmonologist"],
            "joint": ["Rheumatologist"],
            "swelling": ["Rheumatologist"],
            "pain": ["Pain Management Specialist"],
            "fever": ["Infectious Disease Specialist", "Pediatrician"],
            "stomach": ["Gastroenterologist"],
            "abdomen": ["Gastroenterologist"],
            "eye": ["Ophthalmologist"],
            "ear": ["ENT Specialist"],
            "nose": ["ENT Specialist"],
            "skin": ["Dermatologist"],
            "rash": ["Dermatologist"],
            "headache": ["Neurologist"],
            "dizzy": ["Neurologist"],
            "fatigue": ["Endocrinologist"],
            "period": ["Gynecologist"],
            "pregnancy": ["Gynecologist"],
            "injury": ["Trauma Surgeon"],
            "fracture": ["Orthopedic Surgeon"],
        }

        # --- Find matches based on keywords ---
        matched_specialists = []
        for keyword, specs in keyword_map.items():
            if keyword in joined_symptoms:
                matched_specialists.extend(specs)

        # --- Model-based disease prediction ---
        x = vectorize(user_sym)
        probs = MODEL.predict_proba(x)[0]
        top_idx = probs.argmax()
        disease = LE.classes_[top_idx]
        confidence = float(probs[top_idx])

        # --- Use model specialist if no keyword match ---
        if not matched_specialists:
            spec_row = df_map[df_map["Disease"].str.lower() == disease.lower()]
            specialist = (
                spec_row.iloc[0]["Specialist"] if not spec_row.empty else "General Physician"
            )
            matched_specialists = [specialist]

        # --- Build doctor recommendations ---
        results = []
        for spec in matched_specialists[:2]:
            docs = df_doctors[
                df_doctors["Specialization"].str.contains(spec, case=False, na=False)
            ].head(3)

            doctor_list = [
                {
                    "name": doc["Doctor Name"],
                    "specialization": doc["Specialization"],
                    "clinic": doc["Hospital/Clinic"]
                }
                for _, doc in docs.iterrows()
            ]

            results.append({
                "specialist": spec,
                "disease_guess": disease,
                "confidence": round(confidence, 3),
                "doctors": doctor_list
            })

        return jsonify({"recommendations": results})

    except Exception as e:
        print("❌ Error:", str(e))
        return jsonify({"error": "Internal server error", "details": str(e)}), 500


# --- Root route ---
@app.route("/")
def home():
    return jsonify({"message": "Doctor Recommendation API running ✅"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
