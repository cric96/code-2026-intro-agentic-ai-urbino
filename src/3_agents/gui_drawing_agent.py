import uuid

import streamlit as st
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

from drawing_agent_shared import (
    build_local_chat_model,
    chart_image_snapshot,
    create_bar_chart,
    create_line_chart,
    create_pie_chart,
    message_content_to_text,
    newest_chart_image,
)

# 1. Define Tools for "drawing" (with unique filenames to support chat)
@tool
def draw_bar_chart(title: str, categories: list[str], values: list[float]) -> str:
    """Draws a bar chart. Use this tool to COMPARE quantities across different categories."""
    filename = create_bar_chart(title, categories, values)
    return f"Bar chart saved at: {filename}"

@tool
def draw_pie_chart(title: str, labels: list[str], values: list[float]) -> str:
    """Draws a pie chart. Use this tool to show PERCENTAGES or the composition of a total."""
    filename = create_pie_chart(title, labels, values)
    return f"Pie chart saved at: {filename}"

@tool
def draw_line_chart(title: str, x_values: list[str], y_values: list[float]) -> str:
    """Draws a line chart. Use this tool to show a TREND or development over time."""
    filename = create_line_chart(title, x_values, y_values)
    return f"Line chart saved at: {filename}"

# 2. Layout and UI with Streamlit
st.set_page_config(page_title="Drawing Agent Chat", page_icon="🎨")
st.title("🎨 Interactive Drawing Agent")
st.write("Ask the agent to draw or modify a chart! Thanks to memory, it will remember previous data.")

# Initialize UI and chat state (unique thread ID per session)
# thread_id is crucial for LangGraph/MemorySaver to track separate conversations.
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

# 3. LLM and Agent Setup with Memory
@st.cache_resource
def get_agent():
    """
    Creates the agent and caches it so it's not re-initialized on every Streamlit rerun.
    We use MemorySaver to persist the state across different interactions within the same thread.
    """
    memory = MemorySaver()
    llm = build_local_chat_model()
    return create_agent(
        model=llm,
        tools=[draw_bar_chart, draw_pie_chart, draw_line_chart],
        system_prompt=(
            "You are an assistant specializing in data analysis and visualization. "
            "Choose the most appropriate drawing tool (bar, pie, or line) based on the request. "
            "You can answer questions about the previous context and reuse data if the user asks."
        ),
        checkpointer=memory
    )

agent = get_agent()

# Draw chat history in the UI
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "image" in msg and msg["image"]:
            st.image(msg["image"])

# 4. Interaction with the user
if user_input := st.chat_input("Ex: Create a chart for January=10, February=20"):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # Assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Track which images exist before the call
            png_before = chart_image_snapshot()
            
            # Agent call passing the thread_id.
            # The 'thread_id' is used by the checkpointer (MemorySaver) to retrieve 
            # the specific conversation history for this session.
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            response = agent.invoke({"messages": [("user", user_input)]}, config=config)
            
            bot_reply = message_content_to_text(response["messages"][-1].content)
            st.write(bot_reply)
            
            # Check if the tool created a new image
            image_to_save = newest_chart_image(png_before)
            if image_to_save:
                st.image(image_to_save)
            
            # Save in session_state so we don't lose it on next page refreshes
            st.session_state.messages.append({
                "role": "assistant", 
                "content": bot_reply,
                "image": image_to_save
            })

