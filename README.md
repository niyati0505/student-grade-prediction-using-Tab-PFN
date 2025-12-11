Student Grade Prediction using TabPFN
📌 Overview

This project predicts a student's final grade based on academic and personal factors such as study time, previous grades, failures, and absences.
We use TabPFN, a transformer-based model specifically designed for fast and accurate classification on tabular data.

🎯 Objective

To classify students into grade categories (A, B, C, D) and help identify students who may need academic support.

🛠 Tech Stack

Python

Pandas

Scikit-learn

TabPFN (Tabular Prior-Data Fitted Network)

NumPy

Joblib

Tkinter (GUI)

📁 Project Files
book1.csv                 # Dataset
final_project_tabpfn.py   # Model training
predict_gui_tabpfn.py     # Desktop application for prediction
tabpfn_model.pkl          # Saved machine learning model
scaler.pkl                # Saved scaler
README.md                 # Project documentation

🔍 Methodology (High-Level)

Data Cleaning

Remove missing values

Encode categorical features

Scale numerical features

Convert G3 → Grade Category

Marks	Grade
16–20	A
12–15	B
8–11	C
0–7	D

Model Training

Train a TabPFNClassifier on the processed data

Evaluate using accuracy and classification report

GUI Development

Tkinter-based application

User inputs student attributes → model predicts grade

📊 Sample Accuracy
Accuracy: ~0.65 – 0.80


(Depends on train-test split)

💡 Features Considered

Previous grades (G1, G2)

Study time

Failures

Parental education

Support systems

Absences

Health

Activities

🖥 How to Run
1️⃣ Install Dependencies
pip install tabpfn pandas scikit-learn joblib

2️⃣ Train the Model
python final_project_tabpfn.py

3️⃣ Run the Desktop App
python predict_gui_tabpfn.py
