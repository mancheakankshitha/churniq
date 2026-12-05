"""ChurnIQ training pipeline: preprocessing -> 4-model comparison (5-fold CV) -> XGBoost tuning -> out-of-fold threshold
-> hold-out evaluation -> SHAP explainability. Writes everything the dashboard needs to outputs/."""
import json, os, joblib, numpy as np, pandas as pd, shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

if not os.path.exists("data/churn.csv"):
    import download_data  # noqa
os.makedirs("outputs", exist_ok=True)
df = pd.read_csv("data/churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
y = (df.Churn == "Yes").astype(int); X = df.drop(columns=["customerID", "Churn"])
num = X.select_dtypes("number").columns.tolist(); cat = [c for c in X.columns if c not in num]
pre = ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42); spw = (ytr == 0).sum() / (ytr == 1).sum()

base = {"Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=.05, scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1)}
cvs = {}
for n, m in base.items():
    cvs[n] = round(cross_val_score(Pipeline([("pre", pre), ("m", m)]), Xtr, ytr, cv=cv, scoring="roc_auc").mean(), 4); print(f"{n:20s} CV AUC {cvs[n]}")

# Final model: XGBoost (handles imbalance via scale_pos_weight, supports exact SHAP) tuned with GridSearch
gs = GridSearchCV(Pipeline([("pre", pre), ("m", XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1))]),
                  {"m__max_depth": [2, 3, 4], "m__learning_rate": [.03, .05, .1], "m__n_estimators": [150, 300], "m__subsample": [.8, 1.0]},
                  cv=cv, scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr)
model = gs.best_estimator_; cvs["XGBoost (tuned)"] = round(gs.best_score_, 4); print("Tuned XGBoost CV AUC", cvs["XGBoost (tuned)"], gs.best_params_)

# threshold chosen on out-of-fold TRAIN predictions (no leakage from the test set)
oof = cross_val_predict(model, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
ths = np.linspace(.1, .9, 81); th = float(ths[np.argmax([f1_score(ytr, oof >= t) for t in ths])])
p = model.predict_proba(Xte)[:, 1]; pr = (p >= th).astype(int)
fpr, tpr, _ = roc_curve(yte, p); pp, rr, _ = precision_recall_curve(yte, p)
M = dict(best_model="XGBoost (tuned)", best_params=gs.best_params_, threshold=round(th, 2), cv_auc=cvs, n_train=len(Xtr), n_test=len(Xte),
         accuracy=round(accuracy_score(yte, pr), 4), precision=round(precision_score(yte, pr), 4), recall=round(recall_score(yte, pr), 4),
         f1=round(f1_score(yte, pr), 4), roc_auc=round(roc_auc_score(yte, p), 4), pr_auc=round(average_precision_score(yte, p), 4),
         confusion=confusion_matrix(yte, pr).tolist(), fpr=fpr[::max(1, len(fpr)//200)].tolist(), tpr=tpr[::max(1, len(tpr)//200)].tolist())
print({k: M[k] for k in ["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]})

# SHAP (exact TreeExplainer on the transformed feature space)
names = [n.replace("n__", "").replace("c__", "").replace("_", " = ", 1) if n.startswith("c__") else n.replace("n__", "") for n in model.named_steps["pre"].get_feature_names_out()]
Xt = pd.DataFrame(model.named_steps["pre"].transform(Xte), columns=names)
samp = Xt.sample(min(600, len(Xt)), random_state=1)
sv = shap.TreeExplainer(model.named_steps["m"]).shap_values(samp)
pd.DataFrame(sv, columns=names).to_csv("outputs/shap_values.csv", index=False); samp.to_csv("outputs/shap_features.csv", index=False)
joblib.dump(model, "outputs/model.joblib"); json.dump(M, open("outputs/metrics.json", "w"))
te = Xte.copy(); te["actual"] = yte.values; te["proba"] = p; te.to_csv("outputs/test_scored.csv", index=False)
print("Top SHAP drivers:", pd.Series(np.abs(sv).mean(0), index=names).nlargest(5).round(3).to_dict())
