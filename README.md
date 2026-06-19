# 🏦 Customer Churn Prediction using Artificial Neural Networks

A complete end-to-end Deep Learning project that predicts whether a bank customer is likely to leave the bank (churn) using an Artificial Neural Network (ANN) built with TensorFlow and Keras.

The project covers the full machine learning workflow including data preprocessing, feature engineering, model training, evaluation, serialization of preprocessing pipelines, and deployment using Streamlit. Customer churn prediction is a widely used business application because retaining existing customers is often more cost-effective than acquiring new ones.

---

## 🚀 Live Demo

**Streamlit App:**
https://ann-classification-churn-okljadtfkrolnuhv2fpi6i.streamlit.app/
---

## 📌 Problem Statement

Banks lose customers due to various factors such as low engagement, demographic differences, account behavior, and service usage patterns.

The goal of this project is to predict:

**Will a customer churn or stay with the bank?**

This prediction can help businesses proactively identify at-risk customers and improve retention strategies.

---

## 📊 Dataset

The model is trained on the popular Bank Customer Churn dataset containing customer information such as:

* Credit Score
* Geography
* Gender
* Age
* Tenure
* Balance
* Number of Products
* Credit Card Ownership
* Active Membership Status
* Estimated Salary

**Target Variable**

* `Exited = 1` → Customer Churned
* `Exited = 0` → Customer Retained

---

## 🛠️ Tech Stack

### Languages & Libraries

* Python
* TensorFlow / Keras
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib
* Streamlit

### Machine Learning Concepts

* Artificial Neural Networks (ANN)
* Feature Encoding
* Feature Scaling
* Binary Classification
* Model Evaluation
* Probability-Based Prediction

---

## ⚙️ Data Preprocessing

### Label Encoding

The `Gender` feature is transformed into numerical format using Label Encoding.

### One-Hot Encoding

The `Geography` feature is converted into multiple binary columns using One-Hot Encoding.

### Feature Scaling

Numerical features are standardized using `StandardScaler` to improve ANN training performance.

Saved preprocessing artifacts:

```text
label_encoder_gender.pkl
onehotencoder.pkl
scaler.pkl
```

---

## 🧠 Neural Network Architecture

The model is implemented using TensorFlow/Keras Sequential API.

Architecture:

```text
Input Layer
     ↓
Dense Layer (ReLU)
     ↓
Dense Layer (ReLU)
     ↓
Output Layer (Sigmoid)
```

Output:

```text
0 → Customer stays
1 → Customer churns
```

---

## 📂 Project Structure

```text
ANN-Classification-Churn/
│
├── app.py
├── experiments.ipynb
├── prediction.ipynb
├── model.h5
├── scaler.pkl
├── label_encoder_gender.pkl
├── onehotencoder.pkl
├── requirements.txt
├── runtime.txt
└── README.md
```

---

## 🎯 Features

* Interactive Streamlit interface
* Real-time customer churn prediction
* Automatic preprocessing pipeline
* Probability-based prediction output
* Reusable trained model
* Deployment-ready structure

---

## 💻 Installation

### Clone Repository

```bash
git clone https://github.com/Rajeevydvv/ANN-Classification-Churn.git
cd ANN-Classification-Churn
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

Linux / Mac:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Application

```bash
streamlit run app.py
```

---

## 🔮 Example Prediction

### Customer Input

```text
Credit Score: 600
Age: 45
Balance: 100000
Products: 1
Active Member: No
```

### Output

```text
Churn Probability: 78.3%

Customer is likely to churn.
```

---

## 📈 Future Improvements

* Hyperparameter tuning
* Dropout regularization
* Early Stopping callbacks
* TensorBoard monitoring
* Docker containerization
* Cloud deployment (AWS/GCP/Azure)
* Explainable AI using SHAP

---

## 📚 Key Learnings

Through this project I learned:

* Building Artificial Neural Networks using TensorFlow
* Handling categorical data using encoding techniques
* Feature scaling for deep learning models
* Model serialization using Pickle
* Building interactive ML applications with Streamlit
* Deploying machine learning models for real-world usage

---

## 👨‍💻 Author

Rajeev Yadav

GitHub: https://github.com/Rajeevydvv

---

## ⭐ If you found this project useful

Consider giving the repository a star and sharing feedback.
