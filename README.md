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
- `app_v5.py` - Main Streamlit application
- `data/` - Dataset files
- `models/` - Trained machine learning models
- `training/` - Model training scripts
- `requirements.txt` - Required Python libraries

## Website Screenshots

1. Home Page

The Home Page displays the main dashboard of the AI-Based Phishing Fraud Detection System.
<img width="1892" height="847" alt="Screenshot 2026-12-27 120230" src="https://github.com/user-attachments/assets/790e31c2-58d1-471f-a139-0508e5b1e2f4" />

<img width="1895" height="907" alt="Screenshot 2026-12-27 120251" src="https://github.com/user-attachments/assets/4bf8fc8a-df10-4104-8d88-0cc435023aa6" />


2. URL Scanner

This module checks URLs and predicts whether they are potentially phishing or legitimate.
<img width="1462" height="832" alt="Screenshot 2026-12-27 120608" src="https://github.com/user-attachments/assets/f23eaa4c-b3e8-4f5e-af84-223563b9a186" />

3. SMS / Email Checker

This module analyzes SMS and email messages to identify potentially fraudulent messages.
<img width="1306" height="916" alt="Screenshot 2026-12-27 120834" src="https://github.com/user-attachments/assets/b57f1a37-2016-4617-bec9-1811aec9265f" />

4. Transaction Checker

This module analyzes transaction details to identify potentially suspicious transactions.
<img width="1592" height="922" alt="Screenshot 2026-12-27 121347" src="https://github.com/user-attachments/assets/63ed1efb-bcf7-4e00-8756-e1310fc64290" />

5. Fake Job Checker

This module checks job-related messages for potentially fraudulent content.
<img width="1282" height="896" alt="Screenshot 2026-12-27 121014" src="https://github.com/user-attachments/assets/ff32a78a-376d-4851-b8fe-4c595a364841" />

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app_v5.py
```

## Note
This is an academic demonstration project. Its predictions are not guaranteed to detect all real-world fraud.
