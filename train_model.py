# train_model.py
from pathlib import Path
import pickle
from sklearn import datasets
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# เตรียมที่เก็บโมเดล
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "iris_model.pkl"

# 1) โหลดข้อมูล Iris
iris = datasets.load_iris()
X, y = iris.data, iris.target
target_names = iris.target_names.tolist()             # ['setosa','versicolor','virginica']
feature_names = iris.feature_names                    # ชื่อฟีเจอร์ 4 ตัว

# 2) แบ่งข้อมูล
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 3) โมเดล (Pipeline: StandardScaler + LogisticRegression)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000))
])

# 4) เทรน
pipe.fit(X_train, y_train)

# 5) ประเมิน
y_pred = pipe.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("========== Evaluation ==========")
print(f"✅ Accuracy (test): {acc:.4f}")
print(classification_report(y_test, y_pred, target_names=target_names))

# 6) บันทึกเป็น .pkl (รวมโมเดล+เมทาดาต้า)
bundle = {
    "model": pipe,
    "target_names": target_names,
    "feature_names": feature_names,
    "model_version": "1.0.0"
}
with open(MODEL_PATH, "wb") as f:
    pickle.dump(bundle, f)
print(f"💾 Saved model to: {MODEL_PATH.resolve()}")
