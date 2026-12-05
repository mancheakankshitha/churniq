# ChurnIQ: Customer Churn Prediction, Explainability & Retention ROI
Real dataset: Telco Customer Churn (7,043 customers, 21 features).

**Pipeline:** cleaning -> EDA -> 4 models compared with 5-fold CV (Logistic Regression, Random Forest, Gradient Boosting, XGBoost)
-> XGBoost GridSearch tuning (scale_pos_weight for class imbalance) -> threshold chosen on out-of-fold predictions
-> hold-out evaluation -> SHAP explainability -> retention-ROI simulator -> Streamlit dashboard.

## Run in VS Code
```
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python download_data.py          # skip if data/churn.csv already exists (Kaggle file works too)
python train.py                  # prints your metrics, writes outputs/
streamlit run app.py
```

## Dashboard pages
Overview · EDA & Insights · Model Performance (live threshold slider) · SHAP Explainability (beeswarm + dependence) ·
Business Impact (risk tiers, campaign profit simulator, download target list) · Predict Customer (probability + SHAP reasons + actions)

## Resume bullet (use the numbers train.py prints on your machine)
Built an end-to-end customer churn system on 7,043 telecom customers (Python, XGBoost, SHAP, Streamlit): compared 4 models with
5-fold CV, tuned XGBoost with GridSearch to reach ROC-AUC 0.85 and ~74% recall, explained predictions with SHAP (contract type and
tenure as top drivers), and shipped a 6-page dashboard with a retention-ROI simulator.
