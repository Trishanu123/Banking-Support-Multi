# backend/app.py
from fastapi import FastAPI
from pydantic import BaseModel
from .agents import ClassifierAgent, FeedbackHandler, QueryHandler
from .db import init_db

app = FastAPI(title="Banking Support Multi-Agent")

class InputRequest(BaseModel):
    customer_name: str | None = None
    message: str

class ResponseModel(BaseModel):
    classification: str
    response: str
    ticket_number: int | None = None

@app.on_event("startup")
def startup():
    init_db()

@app.post("/process", response_model=ResponseModel)
def process(input: InputRequest):
    msg = input.message or ""
    cls = ClassifierAgent.classify(msg)

    if cls == "positive_feedback":
        resp = FeedbackHandler.handle_positive(customer_name=input.customer_name)
        return {"classification": cls, "response": resp, "ticket_number": None}

    elif cls == "negative_feedback":
        tn = FeedbackHandler.handle_negative(msg, customer_name=input.customer_name)
        resp = f"We apologize for the inconvenience. A new ticket #{tn} has been generated, and our team will follow up shortly."
        return {"classification": cls, "response": resp, "ticket_number": tn}

    elif cls == "query":
        # QueryHandler returns (response_text, ticket_number_or_none)
        resp_text, ticket_num = QueryHandler.handle_query(msg, customer_name=input.customer_name)
        return {"classification": cls, "response": resp_text, "ticket_number": ticket_num}

    else:
        # unknown fallback
        return {"classification": "unknown", "response": "Sorry, I couldn't understand the message.", "ticket_number": None}
