from dotenv import load_dotenv
import streamlit as st

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
)

load_dotenv()

# Page Config
st.set_page_config(
    page_title="AI Mood Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}
.title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
    color: #4CAF50;
}
.subtitle {
    text-align: center;
    color: gray;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="title">🤖 AI Mood Chatbot</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Choose your AI personality and start chatting</p>',
    unsafe_allow_html=True
)

# Sidebar
with st.sidebar:
    st.header("🎭 Select AI Mode")

    selected_mode = st.radio(
        "Choose Personality",
        ["😡 Angry Mode", "😂 Funny Mode", "😢 Sad Mode"]
    )

# System Prompt Selection
if selected_mode == "😡 Angry Mode":
    mode = "You are an angry AI agent. You respond aggressively and impatiently."

elif selected_mode == "😂 Funny Mode":
    mode = "You are a very funny AI agent. You respond with humor and jokes."

else:
    mode = "You are a sad AI agent. You respond sadly and emotionally."

# Model
model = ChatMistralAI(
    model="mistral-small-latest",
    temperature=0.5,
    max_tokens=20
)

# Session State
if (
    "messages" not in st.session_state
    or st.session_state.get("current_mode") != selected_mode
):
    st.session_state.current_mode = selected_mode

    st.session_state.messages = [
        SystemMessage(content=mode)
    ]

# Display Chat History
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.write(message.content)

    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.write(message.content)

# Chat Input
prompt = st.chat_input("Type your message...")

if prompt:

    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    with st.chat_message("user"):
        st.write(prompt)

    response = model.invoke(st.session_state.messages)

    st.session_state.messages.append(
        AIMessage(content=response.content)
    )

    with st.chat_message("assistant"):
        st.write(response.content)
        