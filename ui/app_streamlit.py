# ui/app_streamlit.py
import streamlit as st
import requests
import os

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.title("Banking Support Multi-Agent Simulator")

name = st.text_input("Customer name")
message = st.text_area("Customer message", height=120)
if st.button("Send"):
    payload = {"customer_name": name or None, "message": message}
    resp = requests.post(f"{BACKEND_URL}/process", json=payload)
    if resp.status_code==200:
        data = resp.json()
        st.write("**Classification:**", data["classification"])
        st.write("**Response:**", data["response"])
        if data.get("ticket_number"):
            st.success(f"Ticket created: #{data['ticket_number']}")
    else:
        st.error(f"Backend error: {resp.text}")

st.markdown("---")
st.subheader("Logs (simulate)")
st.info("Logs are written to backend/logs/ — check prompt traces and DB actions there in a real setup.")
