# 🏦 Credit Risk Scoring System (End-to-End ML Project)

An end-to-end **Credit Risk Scoring System** that predicts the **probability of loan default** using machine learning and serves predictions through a **FastAPI backend** with an interactive **Streamlit frontend**.

This project mirrors how real-world banks and financial institutions assess loan applications.

---

## 🚀 Key Features

- 📊 **Machine Learning Model**
  - Logistic Regression trained on real loan data
  - Handles class imbalance
  - Outputs probability of default (not just binary prediction)

- ⚙️ **Backend API (FastAPI)**
  - REST API for real-time predictions
  - Input validation to prevent incorrect inference
  - Swagger documentation available

- 🖥️ **Frontend (Streamlit)**
  - Interactive UI for entering applicant details
  - Displays probability of default and risk category
  - Business-friendly risk labels

- 🧠 **Risk Logic**
  - Conservative classification to avoid false positives
  - Risk categories based on probability thresholds

---

## 🧩 Tech Stack

- **Programming Language:** Python  
- **Machine Learning:** scikit-learn  
- **Backend:** FastAPI, Uvicorn  
- **Frontend:** Streamlit  
- **Model Serialization:** joblib  
- **Data Processing:** pandas, NumPy  

---

## 📂 Project Structure

```text
credit-risk-scoring/
│
├── api/
│   ├── __init__.py
│   └── main.py          # FastAPI backend
│
├── data/
│   └── Loan_Default.csv # Dataset (ignored via .gitignore)
│
├── model/
│   └── credit_model.pkl # Trained model + scaler + feature list
│
├── app.py               # Streamlit frontend
├── train_model.py       # Model training script
├── requirements.txt     # Python dependencies
├── .gitignore
└── README.md
```

---

## 🧠 Model Overview

- Algorithm: Logistic Regression
- Target: Loan Default (0 = No Default, 1 = Default)
- Features: Numeric loan and applicant attributes:
 - Loan amount
 - Interest rate
 - Credit score
 - Loan-to-Value (LTV)
 - Debt-to-Income ratio (DTI)
 - Income, loan term, property value, etc.

- Risk Categorization (Default Probability	Risk Category)
< 0.30	Low Risk
0.30 – 0.60	Medium Risk
> 0.60	High Risk

---

## ▶️ Running the Project Locally
1️⃣ **Clone the Repository**
```bash
git clone <your-repo-url>
cd credit-risk-scoring
```

2️⃣ **Create and Activate Virtual Environment**
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
```

3️⃣ **Install Dependencies**
```bash
pip install -r requirements.txt
```

4️⃣ **Train the Model**
```bash
python train_model.py
```

This creates:
```bash
model/credit_model.pkl
```

5️⃣ **Start FastAPI Backend**
```bash
uvicorn api.main:app --reload
```

Backend available at:
```bash
http://127.0.0.1:8000
```

Swagger documentation:
```bash
http://127.0.0.1:8000/docs
```

6️⃣ Start Streamlit Frontend
Open a new terminal, activate .venv, then:
```bash
streamlit run app.py
```

App runs at:
```bash
http://localhost:8501
```

---

## 🧪 How It Works

- User enters applicant financial details in Streamlit UI
- UI sends request to FastAPI /predict endpoint
- Model returns probability of default
- Risk category is displayed visually
- This setup mimics real internal bank risk assessment tools.

---

## 📈 Observations

- Model is intentionally conservative
- High-risk classification requires multiple consistent risk indicators
- Avoids misclassification based on a single weak signal
- Demonstrates realistic ML decision behavior

---

## 🧠 Key Learnings

- Handling imbalanced financial datasets
- Feature consistency in credit modeling (LTV, income, loan amount)
- Deploying ML models via REST APIs
- Building production-style ML pipelines
- Creating business-facing ML applications

---

## 🔮 Future Enhancements

- Input validation with realistic ranges
- Auto-calculation of derived features (LTV, DTI)
- Model explainability (SHAP)
- Threshold tuning for different business policies
- Cloud deployment

---

## 👤 Author

Mrudul Jadhav
BTech Computer Science (AI & ML)
Aspiring ML / Data Analyst Intern