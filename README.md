# ⚙️ Predictive Maintenance AI

### A Machine Learning Project to Predict Machine Failure Risk

## 📌 About the Project

Predictive Maintenance AI is a project that helps us understand whether a machine is working properly or has a chance of developing a problem.

It takes four machine details as input:
- Temperature
- Vibration
- Pressure
- Machine Age

Using these details, the AI model predicts the chance of machine failure and shows whether the machine has low, medium, or high risk.

I built this project using Python, Machine Learning, and Streamlit.

## 🎯 Why Did I Build This Project?

Machines are used in factories and industries every day.

Sometimes machines stop working suddenly. This can waste time and money.

I wanted to build a system that can check machine readings and help identify possible failure risks before a problem occurs.

## 💡 What Does This Project Do?

- Takes machine readings from the user.
- Checks temperature, vibration, pressure, and machine age.
- Uses a machine learning model to predict failure risk.
- Shows the machine's health score.
- Saves previous predictions.
- Shows graphs of machine readings.
- Allows users to download prediction history and reports.

## 🛠️ Technologies Used

| Technology | Why I Used It |
|---|---|
| Python | To write the project code |
| Pandas | To work with data |
| NumPy | To create sample data |
| Scikit-learn | To train the AI model |
| Streamlit | To create the dashboard |
| Joblib | To save and load the trained model |

## 🤖 How Does It Work?

My project works in these simple steps:

1. The user enters machine readings using sliders.
2. The readings are sent to the trained machine learning model.
3. The model calculates the chance of machine failure.
4. The system shows the risk level.
5. It also displays a machine health score.
6. The prediction is saved in the history.

## 🧠 Machine Learning Model

I used a **Random Forest Classifier** for this project.

It learns from sample machine data and uses the input readings to predict the chance of failure.

The result is divided into three categories:

- 🟢 Low Risk – The machine has a low predicted chance of failure.
- 🟡 Medium Risk – The machine needs attention.
- 🔴 High Risk – The machine needs inspection.

## 📊 Model Performance

The project also shows how well the machine learning model performs.

It displays:
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Feature Importance

These help us understand the model's performance and which machine readings are important for its predictions.

## ✨ Main Features

1. Machine input controls.
2. AI-based failure prediction.
3. Machine health score.
4. Failure risk display.
5. Prediction confidence.
6. Machine sensor graphs.
7. Prediction history with date and time.
8. Downloadable CSV file.
9. Downloadable maintenance report.
10. Model performance dashboard.

## ⚠️ Project Limitation

This project uses sample data and has not yet been tested with real machines.

## 👩‍💻 Project Details

**Project Name:** Predictive Maintenance AI

**Project Type:** Machine Learning Project

**Language:** Python

**Framework:** Streamlit

**Year:** 2026
