# AI-Based Phishing Fraud Detection System

## Project Overview
This project uses Machine Learning to identify potentially fraudulent URLs, SMS messages, and financial transactions.

## Features
- URL Phishing Detection
- SMS and Email Fraud Detection
- Transaction Fraud Detection
- Fake Job Message Checking
- Streamlit Web Application

## Technologies Used
- Python
- Machine Learning
- Scikit-learn
- Pandas
- Streamlit
- Joblib

## Project Structure
- `app_updated.py` - Main Streamlit application
- `data/` - Dataset files
- `models/` - Trained machine learning models
- `training/` - Model training scripts
- `requirements.txt` - Required Python libraries

## Website Screenshots

1. Home Page

The Home Page displays the main dashboard of the AI-Based Phishing Fraud Detection System.
<img width="1907" height="966" alt="image" src="https://github.com/user-attachments/assets/1e1299de-33d1-4c24-82c7-b6bef307778f" />

2. URL Scanner

This module checks URLs and predicts whether they are potentially phishing or legitimate.
<img width="1908" height="972" alt="Screenshot 2026-12-21 175134" src="https://github.com/user-attachments/assets/941449ea-3559-49ea-8c96-309e40c99336" />

3. SMS / Email Checker

This module analyzes SMS and email messages to identify potentially fraudulent messages.
<img width="1912" height="832" alt="Screenshot 2026-12-21 175156" src="https://github.com/user-attachments/assets/214ba0f6-65f2-4b5f-bb71-0cc4060ec45c" />

4. Transaction Checker

This module analyzes transaction details to identify potentially suspicious transactions.
<img width="1902" height="965" alt="Screenshot 2026-12-21 175313" src="https://github.com/user-attachments/assets/9ec484b5-b239-4d14-82fe-e3742cc5358a" />

5. Fake Job Checker

This module checks job-related messages for potentially fraudulent content.
<img width="1902" height="930" alt="Screenshot 2026-12-21 175338" src="https://github.com/user-attachments/assets/49bb7a0c-f192-4a62-9741-c76faad9d052" />

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app_updated.py
```

## Note
This is an academic demonstration project. Its predictions are not guaranteed to detect all real-world fraud.
