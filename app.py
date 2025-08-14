# app.py
from flask import Flask, request, jsonify
from pathlib import Path
import numpy as np
import joblib
import traceback

app = Flask(__name__)

MODEL_PATH = Path("models/iris_model.pkl")
bundle = None
model = None
target_names = ["setosa", "versicolor", "virginica"]
feature_names = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
model_version = "N/A"

# โหลดโมเดลตอนสตาร์ต
try:
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        model = bundle.get("model")
        target_names = bundle.get("target_names", target_names)
        feature_names = bundle.get("feature_names", feature_names)
        model_version = bundle.get("model_version", "N/A")
        print(f"✅ Model loaded: {MODEL_PATH}")
    else:
        print("⚠️ Model file not found. Run train_model.py first.")
except Exception as e:
    print("❌ Failed to load model:", e)
    traceback.print_exc()

@app.get("/")
def root():
    return (
        "<h2>Iris Prediction API</h2>"
        "<p>Use <code>POST /predict</code> with JSON "
        "{'features':[5.1,3.5,1.4,0.2]}</p>"
    )

@app.get("/health")
def health():
    return jsonify({
        "status": "ok" if model is not None else "model_not_loaded",
        "model_version": model_version
    })

@app.get("/metadata")
def metadata():
    return jsonify({
        "target_names": target_names,
        "feature_names": feature_names,
        "model_version": model_version
    })

@app.post("/predict")
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Run train_model.py first."}), 500

    data = request.get_json(silent=True)
    if not data or "features" not in data:
        return jsonify({"error": "JSON body must include 'features'"}), 400

    try:
        feats = np.array(data["features"], dtype=float)
        if feats.size != 4:
            return jsonify({"error": "features must have exactly 4 numbers"}), 400
        feats = feats.reshape(1, -1)

        pred_idx = int(model.predict(feats)[0])
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(feats)[0].tolist()
        else:
            probs = [None] * len(target_names)

        # map class->prob
        prob_map = {cls: (probs[i] if probs[i] is not None else None) for i, cls in enumerate(target_names)}

        return jsonify({
            "predicted_index": pred_idx,
            "predicted_class": target_names[pred_idx],
            "probabilities": prob_map,
            "features": data["features"],
            "model_version": model_version
        })
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

if __name__ == "__main__":
    # รันที่พอร์ต 5001
    app.run(host="0.0.0.0", port=5001, debug=True)
