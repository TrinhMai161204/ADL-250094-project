import streamlit as st
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from run_pdf import load_and_index, ask
from run_pdf import EMBED_MODEL, LLM_MODEL, OLLAMA_URL, TEMPERATURE

st.title("CS Handbook Chatbot")
st.write("Ask me about the Computer Science major.")

@st.cache_resource
def load_chatbot():
    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_URL
    )

    db = load_and_index(embeddings)

    llm = OllamaLLM(
        model=LLM_MODEL,
        base_url=OLLAMA_URL,
        temperature=TEMPERATURE,
        num_predict=150
    )

    return db, llm


if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("Clear conversation"):
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Enter your question")

if question:
    with st.chat_message("user"):
        st.write(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("assistant"):
        with st.spinner("Searching the handbook..."):
            db, llm = load_chatbot()
            result = ask(question, db, llm)

        answer = result["answer"]
        st.write(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })