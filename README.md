# 🏥 Health Habit Multi-Class Classification (PyTorch)

## 📌 Project Overview
This project focuses on building a **multi-class classification model** to predict a user's **health habit category** based on lifestyle and health-related data.  
The model is developed using **PyTorch** and follows a complete **machine learning pipeline** including data preprocessing, training, evaluation, and model saving.

---

## 🎯 Problem Statement
Given user health and lifestyle data such as age, BMI, daily steps, sleep hours, junk food frequency, and exercise duration, the goal is to classify users into one of the following categories:

- **0 → Unhealthy**
- **1 → Moderately Healthy**
- **2 → Healthy**

This is a **multi-class classification problem**.

---

## 🧠 Features Used
- Age
- BMI
- Daily Steps
- Sleep Hours
- Junk Food Frequency
- Exercise Minutes

---

## 🛠️ Technologies & Tools
- **Python**
- **PyTorch**
- **NumPy**
- **Pandas**
- **Scikit-learn**
- **Matplotlib**

---

## 🧪 Model Architecture
- Fully Connected Neural Network
- Batch Normalization for stable training
- Dropout for regularization
- ReLU activation
- CrossEntropyLoss for multi-class classification
- Adam Optimizer

---

## 🚀 Project Structure

HealthHabit_MultiClass_Project/
│
├── data/
│ └── dataset.py
│
├── model/
│ └── health_model.py
│
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md


---

## 📊 Evaluation Metrics
The model is evaluated using:
- Accuracy
- Precision (Weighted)
- Recall (Weighted)
- F1-Score (Weighted)

These metrics ensure robust performance evaluation beyond simple accuracy.

---

## ▶️ How to Run the Project

### 1️⃣ Create Virtual Environment
```bash
python -m venv venv

### 2️⃣ Activate Virtual Environment
```bash
venv\Scripts\activate

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt

### 4️⃣ Train the Model
```bash
python train.py
#This will train the model and save it as:
health_model.pth

### 5️⃣ Evaluate the Model
```bash
python evaluate.py

📈 Results

The trained model achieves good performance across all evaluation metrics, demonstrating effective generalization using techniques like batch normalization, dropout, and data augmentation.

🔮 Future Improvements:

   1).Use a real-world health dataset (e.g., Kaggle)
   2).Add confusion matrix visualization
   3).Hyperparameter tuning
   4).Deploy as a web app using Streamlit or Flask.


👨‍💻 Author
Divyanshu Chouhan
B.Tech (Data Science)