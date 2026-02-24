import streamlit as st
from retrieve import retrieve
from llm import generate_answer

st.title("🌾 Kisan Call Centre Query Assistant")

mode = st.radio("Select Mode:", ["Offline", "Online"])

query = st.text_input("Enter your agricultural query:")

if st.button("Get Answer"):

    results = retrieve(query)

    st.subheader("📘 Offline Answer")
    for r in results:
        st.write("**Q:**", r['Question'])
        st.write("**A:**", r['Answer'])
        st.write("---")

if mode == "Online":
    context = "\n".join([r['Answer'] for r in results])
    ai_answer = generate_answer(context, query)
    st.write(ai_answer)