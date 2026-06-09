# ACKO Insurance Assistant

A Streamlit-based insurance application that provides:

* Customer and Management authentication
* Insurance FAQ chatbot powered by RAG (Retrieval-Augmented Generation)
* Bike insurance premium prediction
* Car insurance premium prediction
* AI-generated premium explanations using Google Gemini
* Customer management dashboard
* MySQL database integration

---

## Features

### Customer Portal

* Customer Registration
* Customer Login
* Insurance FAQ Assistant
* Bike Insurance Quote Generation
* Car Insurance Quote Generation
* AI-powered premium explanation

### Management Portal

* Management Login
* View registered customers
* Dashboard access

### AI Features

* ChromaDB-based FAQ Retrieval System
* Google Gemini Integration
* Insurance recommendation and premium explanation

---

## Project Structure

```text
acko-insurance-app/
│
├── acko_insurance_app.py
│
├── docs/
│   ├── acko_bike_quotation.csv
│   └── acko_car_quotation.csv
│
├── train_model/
│   ├── faq_train.py
│   ├── bike_custom_imputer.py
│   ├── bike_insurance_pipeline.pkl
│   └── car_insurance_pipeline.pkl
│
├── chroma_db/
│   ├── chroma.sqlite3
│   └── vector index files (.bin)
│
├── .env
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Technology Stack

### Frontend

* Streamlit

### Backend

* Python
* MySQL

### Machine Learning

* Scikit-Learn
* Joblib

### Generative AI

* Google Gemini 2.5 Flash

### Vector Database

* ChromaDB

### Data Processing

* Pandas
* NumPy

---

## Installation

### Clone Repository

```bash
git clone https://github.com/your-username/acko-insurance-app.git

cd acko-insurance-app
```

---

### Create Virtual Environment

#### Windows

```bash
python -m venv .venv

.venv\Scripts\activate
```

#### Linux / EC2

```bash
python3 -m venv .venv

source .venv/bin/activate
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_google_gemini_api_key
```

---

## MySQL Database Setup

Create Database:

```sql
CREATE DATABASE acko_db;
```

Update database credentials inside:

```python
DB_CONFIG = {
    "host": "localhost",
    "user": "your_username",
    "password": "your_password",
    "database": "acko_db",
    "port": 3306
}
```

Management users must be inserted manually:

```sql
INSERT INTO users
(full_name,email,password_hash,role)
VALUES
(
'Admin',
'admin@acko.com',
'SHA256_PASSWORD_HASH',
'management'
);
```

---

## Running the Application

```bash
streamlit run acko_insurance_app.py
```

Application will start on:

```text
http://localhost:8501
```

---

## Bike Insurance Prediction

The Bike Insurance Model predicts annual premium based on:

* Customer Age
* City
* City Tier
* Vehicle Make
* Vehicle Model
* Variant
* Segment
* Fuel Type
* Vehicle Age
* Engine CC
* IDV
* NCB Percentage
* Claim History
* Policy Type
* Usage Type
* Add-ons

---

## Car Insurance Prediction

The Car Insurance Model predicts annual premium based on:

* Customer Age
* City
* City Tier
* Vehicle Make
* Vehicle Model
* Variant
* Segment
* Fuel Type
* Vehicle Age
* Engine CC
* IDV
* NCB Percentage
* Claim History
* Policy Type
* Previous Insurer
* Add-ons

---

## FAQ Chatbot

The FAQ assistant uses:

* ChromaDB Vector Store
* Sentence Transformers Embeddings
* Retrieval-Augmented Generation (RAG)

Users can ask questions such as:

* What is Zero Depreciation Cover?
* How do I file a claim?
* What documents are required for renewal?
* What is No Claim Bonus?

---

## Deployment on AWS EC2

### Clone Repository

```bash
git clone <repository-url>

cd acko-insurance-app
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

```bash
nano .env
```

Add:

```env
GEMINI_API_KEY=your_api_key
```

### Start Application

```bash
streamlit run acko_insurance_app.py \
--server.address 0.0.0.0 \
--server.port 8501
```

Open Security Group:

| Type       | Port |
| ---------- | ---- |
| Custom TCP | 8501 |

Access:

```text
http://EC2_PUBLIC_IP:8501
```

---

## Important Notes

Do NOT upload:

```text
.venv/
__pycache__/
.env
```

You SHOULD upload:

```text
docs/
train_model/
chroma_db/
*.pkl
```

if the application depends on pre-trained models and an existing ChromaDB vector store.

---

## Future Improvements

* Policy purchase workflow
* Payment gateway integration
* User profile management
* Insurance claim tracking
* Multi-policy recommendations
* Admin analytics dashboard
* Docker deployment
* CI/CD pipeline

---

## Author

Developed as an AI-powered Insurance Assistant using Streamlit, Machine Learning, ChromaDB, and Google Gemini.
