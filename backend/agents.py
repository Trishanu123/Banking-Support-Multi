# backend/agents.py
import re
import random
import logging
from .db import SessionLocal, SupportTicket
from .llm_client import chat_completion

logger = logging.getLogger("agents")
logger.setLevel(logging.INFO)

class ClassifierAgent:
    """
    Rule-based quick classifier, with LLM fallback (LLM fallback kept minimal).
    Returns 'positive_feedback', 'negative_feedback', or 'query'.
    """
    @staticmethod
    def classify(message: str):
        text = (message or "").lower()
        # Positive signals
        if re.search(r"\b(thank|thanks|appreciate|great|good job|resolved|cheers)\b", text):
            return "positive_feedback"
        # Negative signals
        if re.search(r"\b(not arrived|still hasn.t|didn't|didnt|complain|angry|frustrat|issue|problem|delay)\b", text):
            # If user mentions ticket -> query
            if re.search(r"\bticket\b|\bstatus of\b|\bcheck\b", text):
                return "query"
            return "negative_feedback"
        # Query signals (explicit mention)
        if re.search(r"\bticket\b|\bstatus\b|\bcheck\b|\bwhere is\b|\bhow\b|\bpay\b|\btransfer\b|\baccount\b|\bupi\b|\bneft\b|\bimps\b", text):
            return "query"
        # fallback: return query so LLM can clarify
        return "query"

class FeedbackHandler:
    @staticmethod
    def handle_positive(customer_name=None):
        system_prompt = "You are a helpful, friendly banking support assistant. Produce a warm, concise thank-you message."
        user_prompt = f"CustomerName: {customer_name or 'Customer'}"
        resp = chat_completion(system_prompt, user_prompt, max_tokens=60, temperature=0.2)
        return resp or f"Thank you for your kind words, {customer_name or 'Customer'}! We're happy to support you."

    @staticmethod
    def handle_negative(message, customer_name=None):
        ticket_number = random.randint(100000, 999999)
        db = SessionLocal()
        ticket = SupportTicket(
            ticket_number=ticket_number,
            customer_name=customer_name,
            message=message,
            status="Unresolved"
        )
        db.add(ticket)
        db.commit()
        db.refresh(ticket)
        db.close()
        logger.info(f"Created ticket {ticket_number} for message: {message}")
        return ticket_number

class QueryHandler:
    @staticmethod
    def handle_query(message: str, customer_name: str = None):
        """
        If a ticket number is present, return ticket status.
        Otherwise, forward to Llama 3 (via chat_completion) to answer the user's query
        in a safe, generic manner (no PII requests).
        Returns: (classification_message, ticket_number_or_none)
        """
        # Look for a ticket number (5-7 digits)
        m = re.search(r"\b(\d{5,7})\b", message)
        if m:
            ticket_num = int(m.group(1))
            db = SessionLocal()
            ticket = db.query(SupportTicket).filter_by(ticket_number=ticket_num).first()
            db.close()
            if ticket:
                status = ticket.status
                return f"Your ticket #{ticket_num} is currently marked as: {status}.", ticket_num
            else:
                return f"Ticket #{ticket_num} was not found in our system.", ticket_num

        # No ticket number -> use LLM to answer general queries
        system_prompt = (
            "You are a helpful and safety-conscious banking customer support assistant. "
            "Answer the customer's question concisely and clearly. "
            "Do NOT ask for or request the customer's full PIN, password, or other highly sensitive information. "
            "If the customer asks how to transfer money to an account, provide general safe steps (e.g., using UPI, IMPS, NEFT, bank transfer), "
            "examples of the information typically required (account number, IFSC, beneficiary name), and advise them to confirm details and avoid sharing credentials. "
            "If the question is ambiguous, ask a short clarifying question."
        )
        user_prompt = f"CustomerName: {customer_name or 'Customer'}\nCustomerMessage: {message}"
        llm_resp = chat_completion(system_prompt, user_prompt, max_tokens=300, temperature=0.2)
        if not llm_resp:
            llm_resp = "Sorry, I couldn't generate an answer right now. Could you please clarify your question?"
        return llm_resp, None
