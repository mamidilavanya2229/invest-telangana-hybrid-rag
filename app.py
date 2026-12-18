
import streamlit as st

from rag.generation import generate_answer


st.set_page_config(
    page_title="Invest Telangana RAG Assistant",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Invest Telangana Global Summit 2026")
st.subheader("Hybrid RAG Assistant")

st.write(
    "Ask questions about the Invest Telangana Global Summit 2026 report."
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("View Sources"):
                for source in message["sources"]:
                    st.write(source)

# Chat input
question = st.chat_input("Ask your question here...")

if question:
    # Display user question
    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching the report and generating an answer..."):
            try:
                answer, sources = generate_answer(question)

                st.markdown(answer)

                unique_sources = list(dict.fromkeys(sources))

                if unique_sources:
                    with st.expander("View Sources"):
                        for source in unique_sources:
                            st.write(source)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": unique_sources
                })

            except Exception as error:
                error_message = f"Something went wrong: {error}"
                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })
