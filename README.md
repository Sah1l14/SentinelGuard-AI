# 🛡️ SentinelGuard AI

### Banking Fraud Detection & Explainable Risk Scoring

SentinelGuard AI is a machine learning-based banking fraud detection project that analyzes transaction details and predicts the possibility of fraudulent activity.

It uses a Random Forest classification model and provides an interactive Streamlit dashboard to display fraud risk scores and potential risk factors.

> **Note:** This project uses synthetic transaction data for educational and demonstration purposes. It is not designed for real banking or financial decisions.

## 🚀 Features

- Synthetic banking transaction dataset containing 10,000 records.
- Machine learning-based fraud detection using Random Forest.
- Fraud probability and risk prediction.
- Interactive Streamlit dashboard.
- Transaction analysis using six input features.
- Rule-based explanations of potential transaction risk factors.
- Fraud and normal transaction statistics.

## 🧰 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib
- Seaborn

## 📂 Project Structure

```text
SentinelGuard-AI/
│
├── data/
│   └── transactions.csv
│
├── models/
│   └── fraud_model.pkl
│
├── src/
│
├── screenshots/
│
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd SentinelGuard-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the model

```bash
python train_model.py
```

This generates the synthetic transaction dataset and saves the trained model.

### 6. Run the dashboard

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## 📊 Model Performance

The Random Forest model was evaluated using a test dataset containing 2,000 transactions.

| Metric          | Result |
| --------------- | -----: |
| Accuracy        |    76% |
| Fraud Precision |    28% |
| Fraud Recall    |    62% |
| Fraud F1-Score  |   0.38 |
| ROC-AUC         | 0.8088 |

**Confusion Matrix:**

```text
[[1363  394]
 [  92  151]]
```

These results are from the synthetic demonstration dataset and should not be interpreted as real-world banking performance.

## 📸 Screenshots

### Dashboard Overview

![SentinelGuard Dashboard](screenshots/dashboard.png)

### Fraud Detection Result

![Fraud Detection](screenshots/fraud_detection_result.png)

## 🧠 Risk Explanation

The dashboard identifies potential risk factors using rule-based checks:

1. High transaction amount.
2. Unusual early transaction hours.
3. High transaction frequency.
4. International transaction.
5. Unusual transaction location.
6. New account.

These explanations are rule-based indicators and are not formal SHAP explanations or proof of fraud.

## 🔮 Future Improvements

- Integrate real-world anonymized transaction datasets.
- Improve fraud detection precision.
- Add advanced explainable AI techniques.
- Add transaction history and monitoring.
- Improve dashboard visualization.

## 👨‍💻 Author

**Sahil Sanju Pawar**

AI & Machine Learning Student

GitHub: https://github.com/Sah1l14

LinkedIn: https://linkedin.com/in/sahil-pawar-50105832b/

---

⭐ If you find this project interesting, consider giving it a star!
