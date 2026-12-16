# 🧠 CardoCare AI System

An AI-powered medical assistant that analyzes patient lab reports and answers health questions using Firebase, LangGraph, and Groq LLM.

---

## 📁 Project Structure

```
CardoCare/
├── app/
│   ├── main.py                  # FastAPI entry point
│   ├── api/
│   │   └── routes.py            # API endpoints (/chat)
│   ├── graph/
│   │   └── langgraph_flow.py    # LangGraph routing logic
│   ├── agents/
│   │   ├── orchestrator.py      # Intent detection (Groq)
│   │   ├── medical_agent.py     # Medical report analysis
│   │   ├── rag_agent.py         # Q&A using Firebase + Vector DB
│   │   └── appointment_agent.py # Appointment booking (mock)
│   ├── services/
│   │   ├── config.py            # Environment variables
│   │   ├── firebase_service.py  # Firestore read/write
│   │   └── vector_store.py      # ChromaDB vector search
│   ├── models/
│   │   └── schemas.py           # Pydantic data models
│   └── web_ui/
│       └── simple_chat.py       # Streamlit chat interface
├── app/services/
│   └── firebase_key.json        # Firebase service account key (don't share!)
├── .env                         # Environment variables
└── requirements.txt             # Python dependencies
```

---

## ⚙️ How It Works

```
User Message (Streamlit)
        ↓
    FastAPI /chat
        ↓
  Orchestrator Agent  →  Detects intent using Groq LLM
        ↓
   ┌────────────────────────────────┐
   │                                │
analyze_report               ask_question
   │                                │
Medical Agent              RAG Agent
(loads Firebase data,      (loads Firebase data,
 analyzes with Groq)        searches vector DB,
                            answers with Groq)
   │                                │
   └──────────┬─────────────────────┘
              ↓
        book_appointment
              │
    Appointment Agent
    (returns available slots)
              ↓
        FastAPI Response
              ↓
    Streamlit Chat UI
```

---

## 🔧 Environment Variables (.env)

Create a `.env` file in the root directory:

```env
ENV=dev
MOCK_MODE=false

# Groq AI
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

# Firebase
FIREBASE_PROJECT_ID=your_project_id
FIREBASE_PRIVATE_KEY=your_private_key
FIREBASE_CLIENT_EMAIL=your_client_email

# Vector DB
VECTOR_DB_PATH=./chroma_db

# Cache
CACHE_TTL=300
```

---

## 🔥 Firebase Setup

1. Go to [Firebase Console](https://console.firebase.google.com)
2. Create a Firestore database (default mode)
3. Go to **Project Settings → Service Accounts**
4. Click **Generate new private key** → download the JSON file
5. Place it at: `app/services/firebase_key.json`

### Firestore Data Structure

Collection: `reports`

```
reports/
└── report1
    ├── user_id: "1"           (string)
    ├── lab_report: "..."      (string)  ← the medical report text
    └── processed: false       (boolean)
```

> ⚠️ To add a new report via Python script:

```bash
python -c "
import firebase_admin
from firebase_admin import credentials, firestore

cred = credentials.Certificate('app/services/firebase_key.json')
firebase_admin.initialize_app(cred)
db = firestore.client(database_id='(default)')

db.collection('reports').document('report1').set({
    'user_id': '1',
    'lab_report': 'your report text here',
    'processed': False
})
print('Done!')
"
```

---

## 🚀 How to Run

### 1. Activate virtual environment

```bash
cd C:\Users\YourName\PycharmProjects\CardoCare
.venv\Scripts\activate
```

### 2. Install dependencies (first time only)

```bash
pip install -r requirements.txt
```

### 3. Start FastAPI server

```bash
python -m uvicorn app.main:app
```

> With auto-reload (development):
> ```bash
> python -m uvicorn app.main:app --reload
> ```

### 4. Start Streamlit UI (new terminal)

```bash
streamlit run app/web_ui/simple_chat.py
```

### 5. Open the app

- **Chat UI:** http://localhost:8501
- **API docs:** http://127.0.0.1:8000/docs

---

## 🧪 Example Questions to Test

| Question | Expected Agent |
|---|---|
| "what does my blood test show?" | Medical Agent |
| "analyze my CBC report" | Medical Agent |
| "can you suggest vitamins based on my report?" | RAG Agent |
| "what are my hemoglobin levels?" | RAG Agent |
| "I want to book an appointment" | Appointment Agent |
| "I need to see a cardiologist" | Appointment Agent |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI |
| AI Orchestration | LangGraph |
| LLM | Groq (llama-3.3-70b-versatile) |
| Database | Firebase Firestore |
| Vector Search | ChromaDB |
| UI | Streamlit |
| Language | Python 3.13 |

---

## ⚠️ Important Notes

- **Never share** `firebase_key.json` or `.env` — add them to `.gitignore`
- The `processed` field in Firestore is no longer used to block reads — all reports are always accessible
- ChromaDB runs in-memory (data resets on server restart) due to Windows Application Control restrictions
- Always use `python -m uvicorn` instead of `uvicorn` directly on Windows with strict security policies

---

## 📝 .gitignore (recommended)

```
.env
app/services/firebase_key.json
__pycache__/
.venv/
chroma_db/
*.pyc
```
