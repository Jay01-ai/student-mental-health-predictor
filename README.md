# 🧠 Student Mental Health Burnout Predictor

A machine learning project that predicts **student burnout risk** based on survey data including sleep patterns, screen time, study hours, and anxiety scores.

## 📌 Project Overview

Mental health is a growing concern among students. This project builds a **Logistic Regression classifier** to identify students at high risk of academic burnout — enabling early intervention.

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas | Data manipulation & EDA |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Scikit-learn | ML model & evaluation |

## 📊 Features Used

- `sleep_hours` — average daily sleep
- `screen_time_hrs` — daily screen exposure
- `study_hours` — daily study time
- `social_activity` — social engagement level (low/med/high)
- `anxiety_score` — self-reported anxiety (1–10)

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/Jay01-ai/student-mental-health-predictor
cd student-mental-health-predictor

# 2. Install dependencies
pip install numpy pandas matplotlib scikit-learn

# 3. Run the model
python mental_health_predictor.py
```

## 📈 Results

- **Model:** Logistic Regression
- **Accuracy:** ~82%
- **Output:** Confusion matrix + KDE feature distribution plots

## 📁 Output Files

- `eda_distributions.png` — feature distributions by burnout label
- `confusion_matrix.png` — model prediction results

## 👤 Author

**Jay Taleja** — B.Tech CSE, KIIT University  
📧 jaytaleja2005@gmail.com
