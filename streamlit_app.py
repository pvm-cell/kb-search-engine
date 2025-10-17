import streamlit as st
import requests

st.title("📚 Knowledge Base Search Engine")
query = st.text_input("Ask something:")
if st.button("Search"):
    r = requests.post("http://127.0.0.1:8000/query", json={"question": query})
    st.write(r.json()["answer"])
