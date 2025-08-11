# banking_agent.py
import os
import threading
import json
import datetime
import random
import re
import sqlite3
import requests
from typing import Optional, Tuple

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import streamlit as st

# ----------------------------
# CONFIG & LOGGING PATHS
# ----------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
LOG_DIR = os.path.join("backend", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
PROMPTS_LOG = os.path.join(LOG_DIR, "prompts.log")
ACTIONS_LOG = os.path.join(LOG_DIR, "actions.log")
DB_PATH = os.path.join("backend", "support.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

# ----------------------------
# SIMPLE METRICS
# ----------------------------
metrics = {
    "total_requests": 0,
    "routing_success": 0,
    "routing_failure": 0,
    "tickets_created": 0,
    "llm_calls": 0
}

# ----------------------------
# DATABASE (SQLite) SETUP
# ----------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS support_tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_number INTEGER UNIQUE,
            customer_name TEXT,
            message TEXT,
            status TEXT,
            created_at TEXT
        )
        """
    )
    conn.commit()
    conn.close()

init_db()

def create_ticket_in_db(customer_name: Optional[str], message: str) -> int:
    """Create a unique 6-digit ticket number and insert into DB; return ticket_number."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # ensure unique 6-digit number
    for _ in range(10):
        ticket_number = random.randint(100000, 999999)
        cur.execute("SELECT 1 FROM support_tickets WHERE ticket_number = ?", (ticket_number,))
        if not cur.fetchone():
            break
    else:
        # fallback (shouldn't happen)
        ticket_number = int(datetime.datetime.utcnow().timestamp()) % 900000 + 100000

    created_at = datetime.datetime.utcnow().isoformat()
    cur.execute(
        "INSERT INTO support_tickets (ticket_number, customer_name, message, status, created_at) VALUES (?, ?, ?, ?, ?)",
        (ticket_number, customer_name, message, "Unresolved", created_at)
    )
    conn.commit()
    conn.close()

    # log action
    actions_log({"action": "create_ticket", "ticket_number": ticket_number, "customer_name": customer_name, "message": message, "created_at": created_at})
    metrics["tickets_created"] += 1
    return ticket_number

def get_ticket_status(ticket_number: int) -> Optional[str]:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT status FROM support_tickets WHERE ticket_number = ?", (ticket_number,))
    row = cur.fetchone()
    conn.close()
    if row:
        return row[0]
    return None

def list_tickets(limit: int = 100):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT ticket_number, customer_name, message, status, created_at FROM support_tickets ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows

# ----------------------------
# LOGGING HELPERS
# ----------------------------
def prompts_log(entry: dict):
    with open(PROMPTS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")

def actions_log(entry: dict):
    with open(ACTIONS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")

# ----------------------------
# Llama 3 (Ollama) CALL
# ----------------------------
def call_llama3(system_prompt: str, user_prompt: str, model: str = "llama3", max_tokens: int = 256, temperature: float = 0.2) -> str:
    """
    Call Ollama local API to generate response. Save prompt trace.
    """
    full_prompt = f"System: {system_prompt}\n\nUser: {user_prompt}"
    payload = {"model": model, "prompt": full_prompt, "options": {"num_predict": max_tokens, "temperature": temperature}, "stream": False}
    try:
        metrics["llm_calls"] += 1
        prompts_log({"ts": datetime.datetime.utcnow().isoformat(), "model": model, "system": system_prompt, "user": user_prompt})
        resp = requests.post(OLLAMA_URL, json=payload, timeout=30)
        if resp.status_code != 200:
            prompts_log({"error": True, "status": resp.status_code, "response": resp.text})
            return f"[LLM error: status {resp.status_code}]"
        data = resp.json()
        text = data.get("response") or data.get("text") or data.get("output") or ""
        prompts_log({"ts": datetime.datetime.utcnow().isoformat(), "model": model, "response": text})
        return text.strip()
    except Exception as e:
        prompts_log({"ts": datetime.datetime.utcnow().isoformat(), "error": str(e)})
        return f"[Error calling LLaMA 3: {e}]"

# ----------------------------
# AGENTS
# ----------------------------
class ClassifierAgent:
    @staticmethod
    def classify(message: str) -> str:
        """
        Return one of: 'positive_feedback', 'negative_feedback', 'query'.
        Heuristics + keywords; LLM fallback omitted for simplicity (we assume local heuristics are enough; could call LLM to disambiguate).
        """
        text = (message or "").lower()

        # Positive cues
        if re.search(r"\b(thank|thanks|appreciate|great|good job|resolved|cheers|happy with)\b", text):
            return "positive_feedback"

        # Negative cues
        if re.search(r"\b(not arrived|still hasn'?t|still not|didn'?t arrive|didnt arrive|complain|angry|frustrat|issue|problem|delay|late)\b", text):
            return "negative_feedback"

        # Query cues (explicit requests, how-to, ticket status)
        if re.search(r"\b(ticket|status|check|how|pay|transfer|upi|imps|neft|account|where is)\b", text):
            return "query"

        # Fallback: treat as query to let LLM ask clarifying question or answer
        return "query"

class FeedbackHandler:
    @staticmethod
    def handle_positive(customer_name: Optional[str]) -> Tuple[str, Optional[int]]:
        # Use LLM to generate a warm, personalized thank-you (spec requires LLM-generated)
        system_prompt = "You are a helpful and friendly banking support assistant. Generate a short, warm and personalized thank-you message."
        user_prompt = f"CustomerName: {customer_name or 'Customer'}. Create a short thank-you reply (one or two sentences)."
        resp = call_llama3(system_prompt, user_prompt, max_tokens=60, temperature=0.2)
        # Ensure fallback format if LLM returns empty
        if not resp:
            resp = f"Thank you for your kind words, {customer_name or 'Customer'}! We're delighted to assist you."
        return resp, None

    @staticmethod
    def handle_negative(customer_name: Optional[str], message: str) -> Tuple[str, int]:
        # Create ticket & return empathetic message with ticket number
        ticket_number = create_ticket_in_db(customer_name, message)
        reply = f"We apologize for the inconvenience. A new ticket #{ticket_number} has been generated, and our team will follow up shortly."
        return reply, ticket_number

class QueryHandler:
    @staticmethod
    def handle_query(customer_name: Optional[str], message: str) -> Tuple[str, Optional[int]]:
        # Check for ticket number in message
        m = re.search(r"\b(\d{5,7})\b", message)
        if m:
            ticket_num = int(m.group(1))
            status = get_ticket_status(ticket_num)
            if status:
                return f"Your ticket #{ticket_num} is currently marked as: {status}.", ticket_num
            else:
                return f"Ticket #{ticket_num} was not found in our system.", ticket_num

        # No ticket: use LLM to answer general query (while being safety-conscious)
        system_prompt = (
            "You are a helpful banking support assistant. Answer the customer's question concisely and safely. "
            "Do NOT request full PINs, passwords, or other sensitive credentials. "
            "If they ask how to transfer money, provide general steps (UPI/IMPS/NEFT), mention common required fields (account number, IFSC, beneficiary name), "
            "and advise confirming details and never sharing credentials."
        )
        user_prompt = f"CustomerName: {customer_name or 'Customer'}\nCustomerMessage: {message}"
        resp = call_llama3(system_prompt, user_prompt, max_tokens=300, temperature=0.2)
        if not resp:
            resp = "Sorry, I couldn't generate an answer right now. Could you please clarify your question?"
        return resp, None

# ----------------------------
# FastAPI BACKEND ENDPOINTS
# ----------------------------
app = FastAPI(title="Banking Support Multi-Agent (Single File)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

class InputRequest(BaseModel):
    customer_name: Optional[str] = None
    message: str

class OutputResponse(BaseModel):
    classification: str
    response: str
    ticket_number: Optional[int] = None

@app.post("/process", response_model=OutputResponse)
def process(req: InputRequest):
    metrics["total_requests"] += 1
    message = req.message or ""
    customer_name = req.customer_name

    classification = ClassifierAgent.classify(message)
    ticket_num = None
    response_text = ""

    try:
        if classification == "positive_feedback":
            response_text, ticket_num = FeedbackHandler.handle_positive(customer_name)
            metrics["routing_success"] += 1
        elif classification == "negative_feedback":
            response_text, ticket_num = FeedbackHandler.handle_negative(customer_name, message)
            metrics["routing_success"] += 1
        elif classification == "query":
            response_text, ticket_num = QueryHandler.handle_query(customer_name, message)
            # routing success if we either returned ticket or a meaningful response
            if response_text:
                metrics["routing_success"] += 1
            else:
                metrics["routing_failure"] += 1
        else:
            response_text = "Sorry, I couldn't understand the message."
            metrics["routing_failure"] += 1

        # Logging
        log_entry = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "customer_name": customer_name,
            "message": message,
            "classification": classification,
            "response": response_text,
            "ticket_number": ticket_num
        }
        # append to in-memory logs (also write to file)
        with open(os.path.join(LOG_DIR, "app.log"), "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")

        return {"classification": classification, "response": response_text, "ticket_number": ticket_num}
    except Exception as e:
        metrics["routing_failure"] += 1
        return {"classification": "error", "response": f"Internal error: {e}", "ticket_number": None}

@app.get("/tickets")
def get_tickets(limit: int = 100):
    rows = list_tickets(limit)
    tickets = [
        {"ticket_number": r[0], "customer_name": r[1], "message": r[2], "status": r[3], "created_at": r[4]}
        for r in rows
    ]
    return {"tickets": tickets}

@app.get("/metrics")
def get_metrics():
    return metrics

@app.get("/logs")
def get_logs():
    # return last 200 lines of app.log
    path = os.path.join(LOG_DIR, "app.log")
    if not os.path.exists(path):
        return {"logs": []}
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()[-200:]
    return {"logs": [json.loads(l) for l in lines if l.strip()]}

# ----------------------------
# Streamlit FRONTEND
# ----------------------------
def run_frontend():
    st.set_page_config(page_title="Banking Support Multi-Agent Simulator", layout="centered")
    st.title("🏦 Banking Support Multi-Agent Simulator")

    st.markdown("This demo implements the Capstone requirements: classifier agent, feedback handler (tickets), query handler, LLM responses via Ollama, logs, and a Streamlit UI.")

    with st.form("input_form"):
        customer_name = st.text_input("Customer name", value="")
        customer_message = st.text_area("Customer message", height=120)
        submitted = st.form_submit_button("Submit")

    col1, col2 = st.columns([2, 1])
    with col2:
        st.subheader("Actions")
        if st.button("Sample: Positive feedback"):
            customer_name = "Trishanu Roy"
            customer_message = "Thanks for sorting out my net banking login issue, really appreciate it!"
            submitted = True
        if st.button("Sample: Negative feedback"):
            customer_name = "Trishanu Roy"
            customer_message = "My debit card replacement still hasn't arrived. Please help!"
            submitted = True
        if st.button("Sample: Ticket status query (existing)"):
            # If tickets exist, pick the latest, otherwise instruct user
            tickets = requests.get("http://localhost:8000/tickets").json().get("tickets", [])
            if tickets:
                tn = tickets[0]["ticket_number"]
                customer_message = f"Could you check the status of ticket {tn}?"
                submitted = True
            else:
                st.info("No tickets in DB yet. Create a negative feedback ticket first.")
        if st.button("Sample: General query"):
            customer_name = "Trishanu"
            customer_message = "Hello, I wanted to know how I can pay to this account?"
            submitted = True

    if submitted and customer_message:
        with st.spinner("Processing..."):
            try:
                resp = requests.post("http://localhost:8000/process", json={"customer_name": customer_name, "message": customer_message})
                if resp.status_code == 200:
                    data = resp.json()
                    st.subheader("Result")
                    st.markdown(f"**Classification:** `{data['classification']}`")
                    st.markdown(f"**Response:** {data['response']}")
                    if data.get("ticket_number"):
                        st.success(f"Ticket created: #{data['ticket_number']}")
                else:
                    st.error(f"Backend error: {resp.status_code} {resp.text}")
            except Exception as e:
                st.error(f"Error contacting backend: {e}")

    st.markdown("---")
    st.subheader("Tickets (latest)")
    try:
        t_resp = requests.get("http://localhost:8000/tickets")
        if t_resp.status_code == 200:
            tickets = t_resp.json().get("tickets", [])
            if tickets:
                for t in tickets:
                    st.write(f"#{t['ticket_number']} — {t['customer_name']} — {t['status']} — {t['created_at']}")
                    st.write(f"> {t['message']}")
            else:
                st.info("No tickets yet.")
        else:
            st.error("Unable to fetch tickets.")
    except Exception as e:
        st.error(f"Error fetching tickets: {e}")

    st.markdown("---")
    st.subheader("Logs (last 50)")
    try:
        l_resp = requests.get("http://localhost:8000/logs")
        if l_resp.status_code == 200:
            logs_data = l_resp.json().get("logs", [])[-50:]
            for l in reversed(logs_data):
                st.write(f"[{l['timestamp']}] {l.get('customer_name')} — {l.get('classification')}")
                st.write(f"> {l.get('message')}")
                st.write(f"Response: {l.get('response')}")
        else:
            st.error("Unable to fetch logs.")
    except Exception as e:
        st.error(f"Error fetching logs: {e}")

    st.markdown("---")
    st.subheader("Metrics")
    try:
        m = requests.get("http://localhost:8000/metrics").json()
        st.write(m)
    except Exception as e:
        st.error(f"Error fetching metrics: {e}")

# ----------------------------
# RUN BOTH: BACKEND (uvicorn) + FRONTEND (streamlit)
# ----------------------------
def run_backend():
    # uvicorn.run will block, so run in separate thread when Streamlit invokes main block
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

if __name__ == "__main__":
    # Start backend in a thread then start frontend (Streamlit)
    backend_thread = threading.Thread(target=run_backend, daemon=True)
    backend_thread.start()
    run_frontend()
