# 🧠 Customer Support Ticket Classification System

An end-to-end **NLP-based Customer Support Ticket Classification system**, built using **Deep Learning (Transformers)** and **Classical Machine Learning**, and deployed as a **production-ready FastAPI service with Docker support**.

---

## 📌 Project Overview

Customer support teams receive thousands of tickets daily.  
This project automates ticket categorization using **Natural Language Processing (NLP)** to improve response time and operational efficiency.

### The system supports:
- Baseline ML model (**TF-IDF + Logistic Regression**)
- Deep Learning model (**DistilBERT**)
- REST API for real-time inference
- Dockerized deployment-ready setup

---

## 🎯 Problem Statement

Given a customer support ticket description, predict its category:

- Billing inquiry  
- Cancellation request  
- Product inquiry  
- Refund request  
- Technical issue  

---

## 🧩 Solution Architecture

User Request
|
v
FastAPI REST API
|
+--> TF-IDF + Logistic Regression (Baseline)
|
+--> DistilBERT Transformer (Deep Learning)
|
v
Predicted Category + Confidence Scores


---

## 🛠️ Tech Stack

### Machine Learning & NLP
- Python
- Scikit-learn
- TF-IDF
- Logistic Regression
- HuggingFace Transformers
- DistilBERT
- PyTorch

### Backend & Deployment
- FastAPI
- Uvicorn
- Docker

---

## 📁 Project Structure

Customer_Support_Tickets/
│
├── app/
│ ├── app.py
│ ├── init.py
│
├── notebooks/
│ ├── EDA.ipynb
│ ├── baseline.ipynb
│ ├── bert.ipynb
│
├── data/
│ └── customer_support_tickets_clean.csv
│
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md


> ⚠️ Trained model artifacts are excluded from GitHub and managed separately, following industry best practices.

---

## 🚀 API Endpoints

### Health Check
GET /health


### List Models
GET /models


### Predict Ticket Category
POST /predict


#### Request Body
```json
{
  "ticket_text": "Payment was deducted but order failed",
  "model_type": "baseline"
}
🐳 Run with Docker
docker build -t ticket-classifier-api .
docker run -p 8000:8000 ticket-classifier-api
Open:

http://127.0.0.1:8000/docs
🏆 Resume Highlights
Built an end-to-end NLP system for customer support ticket classification

Implemented classical ML and Transformer-based deep learning models

Deployed a production-ready FastAPI service using Docker

Followed industry-standard ML deployment practices

👤 Author
Subhash Chandra Bose Muda
