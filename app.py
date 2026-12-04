import os
import streamlit as st
from dotenv import load_dotenv
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain_ollama import ChatOllama  # Use ChatOllama for standard LangChain integration
import re
# --- Load Environment Variables ---
load_dotenv()

# --- Configuration ---
DB_FAISS_PATH = "vectorstore/db_faiss_multilingual"
OLLAMA_MODEL_NAME = os.environ.get("OLLAMA_MODEL_NAME")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL")
OLLAMA_USER= os.environ.get("OLLAMA_USER")
OLLAMA_PASS= os.environ.get("OLLAMA_PASS")

# --- Disclaimer ---
DISCLAIMER_MESSAGE = """
\n\n---\n*यो व्यावसायिक चिकित्सा सल्लाहको विकल्प होइन। कुनै पनि स्वास्थ्य समस्याको लागि कृपया डाक्टरसँग सल्लाह लिनुहोस्।*
*This is not a substitute for professional medical advice. Please consult a doctor for any health concerns.*
"""

# --- Prompt Templates ---

# PROMPT 1: For condensing the history into a standalone question (language-aware)
CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template("""
Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question, in its original language.
- If question is in ENGLISH, answer in ENGLISH only
- If question is in NEPALI (नेपाली), answer in NEPALI only
- Match the language exactly
Chat History:
{chat_history}
Follow Up Input: {question}
Standalone question:"""
                                                        )

# PROMPT 2: For generating the final answer
FINAL_ANSWER_PROMPT_TEMPLATE = """
Use the provided context to answer the user's question.
If the context is not directly relevant to the question, state that you don't have information on that specific topic, in the same language as the question.
Provide a concise, helpful answer in the same language as the question.
-Do not provide me thinking answer, give me final answer.
MEDICAL GUIDELINES:
- Provide helpful medical information based on your training
- Always remind users to consult healthcare professionals
- Be clear and concise
- If unsure, say you don't know rather than guessing
Context: {context}
Question: {question}
Answer:
"""


# --- Caching Functions ---

@st.cache_resource
def load_ollama_llm(model_name):
    """Load Ollama LLM"""
    try:
        # Use ChatOllama for the LangChain integration
        llm = ChatOllama(
            model=model_name,
            base_url=OLLAMA_BASE_URL,
            client_kwargs={
                "auth": (OLLAMA_USER, OLLAMA_PASS)
            },
            temperature=0.3
        )
        # Test connection (optional, but good for debugging)
        llm.invoke("Hello")
        st.success(f"✅ Connected to {model_name}")
        return llm
    except Exception as e:
        st.error(f"❌ Error loading Ollama: {e}")
        st.info("Please ensure the Ollama application is running and the model is pulled (`ollama pull <model_name>`).")
        return None


@st.cache_resource
def get_vectorstore():
    """Load FAISS vector store"""
    embedding_model = HuggingFaceEmbeddings(model_name='sentence-transformers/paraphrase-multilingual-mpnet-base-v2')
    try:
        db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
        return db
    except Exception as e:
        st.error(f"Error loading vector store: {e}")
        return None

def clean_llm_output(text):
    """Removes the <think>...</think> tags from the LLM's output."""
    # This regex finds the <think> tag, any characters in between (non-greedy), and the </think> tag, and replaces it with an empty string.
    # The re.DOTALL flag allows the '.' to match newline characters as well.
    cleaned_text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    return cleaned_text.strip()

# --- Main Streamlit App ---

def main():
    st.set_page_config(page_title="Multilingual Medical Chatbot", page_icon="🩺")
    st.title("🩺 चिकित्सा AI")
    st.subheader("Ask in English or नेपाली")

    with st.sidebar:
        st.header("Options")
        if st.button("Clear Chat History"):
            # Reset history for display and internal memory
            st.session_state.messages = [
                {"role": "assistant", "content": "Hello! How can I help you? / नमस्ते! म कसरी मद्दत गर्न सक्छु?"}]
            if "conversation" in st.session_state:
                del st.session_state.conversation
            st.rerun()

    # --- FIX: Pass the required argument to load_ollama_llm() ---
    llm = load_ollama_llm(OLLAMA_MODEL_NAME)
    vectorstore = get_vectorstore()

    if llm is None or vectorstore is None:
        st.stop()

    # Initialize the chain and memory ONCE
    if "conversation" not in st.session_state:
        memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        final_answer_prompt = PromptTemplate(template=FINAL_ANSWER_PROMPT_TEMPLATE,
                                             input_variables=["context", "question"])

        st.session_state.conversation = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=vectorstore.as_retriever(search_kwargs={'k': 5}),
            memory=memory,
            condense_question_prompt=CONDENSE_QUESTION_PROMPT,
            combine_docs_chain_kwargs={"prompt": final_answer_prompt}
        )

    # Initialize visual chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! How can I help you? / नमस्ते! म कसरी मद्दत गर्न सक्छु?"}]

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("timestamp"):
                st.caption(f"Send at {message['timestamp']}")
            if message.get("duration"):
                st.caption(f"Response generated in {message['duration']:.2f} seconds")

    # Accept and process user input
    if user_prompt := st.chat_input("Ask a question..."):
        timestamp= datetime.datetime.now().strftime("%H:%M:%S")
        st.session_state.messages.append({"role": "user", "content": user_prompt, "timestamp": timestamp})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            # We now handle greetings by letting the LLM respond, but we can add a simple guardrail if needed
            with st.spinner("Thinking..."):
                try:
                    # Invoke the conversation chain
                    response = st.session_state.conversation.invoke({'question': user_prompt})
                    answer = response['answer']
                    clean_answer = clean_llm_output(answer)

                    # Add the disclaimer message
                    full_response = clean_answer + DISCLAIMER_MESSAGE

                    st.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})

                except Exception as e:
                    st.error(f"An error occurred: {e}")
                    st.markdown("I'm sorry, I couldn't process your request. Please try again.")


if __name__ == "__main__":
    main()