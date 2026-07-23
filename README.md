# Customer Churn Prediction Engine 🔮

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-%233F4F75.svg?style=for-the-badge&logo=plotly&logoColor=white)

A high-performance, machine-learning-powered web application designed to predict customer churn risk using historical telco data. Built entirely in Python using **Streamlit**, this application features a bespoke, brutalist, monochromatic UI design that strips away noise and focuses purely on actionable analytics.

## 🌟 Features

- **Real-Time Prediction Engine:** Input customer demographic and service data to instantly generate a Churn Probability Score.
- **Risk Assessment Gauge:** A custom-built Plotly gauge chart that categorizes risk into LOW, MED, and HIGH thresholds, paired with automated business recommendations.
- **Historical Analytics Dashboard:** A comprehensive, single-screen dashboard featuring key performance indicators (KPIs) and interactive visualizations (Donut charts, Histograms, Horizontal Bar charts) to analyze macro churn trends.
- **Pre-Trained ML Pipeline:** Powered by a `RandomForestClassifier` trained on the Telco Customer Churn dataset, utilizing `StandardScaler` for optimized feature engineering.

## 🏗️ Architecture

The application is structured into two main components:
1. **Model Pipeline (`train_and_save_model.py`):** An offline script that cleans raw CSV data, encodes categorical features, trains the Random Forest model, and exports the serialized artifacts (Model, Scaler, Feature Columns) via `joblib`.
2. **Web Application (`app.py`):** The live Streamlit frontend. It loads the pre-trained artifacts into memory, constructs the custom HTML/CSS user interface, and dynamically generates Plotly interactive charts.

## 🚀 Getting Started

### Prerequisites
Ensure you have Python 3.9+ installed.

### Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/hey-jan/customer-churn-prediction.git
   cd customer-churn-prediction
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the App Locally

To launch the web interface, execute the following command from the root directory:
```bash
streamlit run app.py
```
The application will boot up and be accessible in your web browser at `http://localhost:8501`.

## 📊 The Dataset
This project utilizes the **Telco Customer Churn** dataset. It includes information about:
- **Customers who left within the last month:** The column is called `Churn`.
- **Services that each customer has signed up for:** Phone, multiple lines, internet, online security, online backup, device protection, tech support, and streaming TV/movies.
- **Customer account information:** How long they’ve been a customer (tenure), contract, payment method, paperless billing, monthly charges, and total charges.
- **Demographic info about customers:** Gender, age range (SeniorCitizen), and if they have partners and dependents.

## 🎨 UI/UX Design Philosophy
The application was designed with a strict **Neo-Brutalist / Monochromatic aesthetic**. By completely eliminating color (relying strictly on `#000000` and `#FFFFFF`, with gray accents), the UI forces the user to focus on the data architecture and the high-contrast analytical insights without visual distraction. Custom CSS is heavily injected into Streamlit to override native component styling and enforce rigid, responsive dimensional constraints.
