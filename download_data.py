"""Downloads the real Telco Customer Churn dataset (IBM sample data, same as the Kaggle version)."""
import os, urllib.request
os.makedirs("data", exist_ok=True)
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
urllib.request.urlretrieve(url, "data/churn.csv")
print("Saved data/churn.csv")
