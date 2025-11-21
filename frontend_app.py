"""Modules providing function to create streamlit App"""
import os
import streamlit as st
from langchain_core.messages import HumanMessage
from Agentic_AI_Groq.extract_agent_ocr import graph_building, return_temp_file


def main():
    """Main Function"""
    st.set_page_config("Extraction Agent App")
    st.header("📚 Extraction Agent")

    # Initialize the chat history if not already in session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "download_ready" not in st.session_state:
        st.session_state.download_ready = False
    if "temp_ppt_path" not in st.session_state:
        st.session_state.temp_ppt_path = ""

    with st.sidebar:
        st.header("⚙️ Configuration")
        selected_model = st.selectbox(
            "Choose Model",
            ["llama-3.3-70b-versatile", "llama3-70b-8192"],
            index=0
        )

    # Get file path from session state
    file_path = st.session_state.get("file_path", None)

    # User input area using text_area to prevent enter submission
    user_question = st.chat_input(
        "Ask a Query or Extract any documents ...", key="user_question")
    if user_question:
        user_message = HumanMessage(content=user_question, name="Human")
        st.session_state.chat_history.append(("Human", user_message.content))
        agent_message = "Agent"
        # Get the response from the agent
        if file_path:
            user_message.content = user_question + f" {file_path}"
        messages = [user_message]
        response = graph_building(messages, selected_model)
        if len(response["messages"]) > 2:
            tool_message_content = response["messages"][2].content
            tool_name = response["messages"][2].name
            agent_message = f"Content: {tool_message_content} \n\n Tool name: {tool_name}"
        else:
            ai_message_content = response["messages"][1].content
            agent_message = ai_message_content

        # Add agent's response to chat history
        st.session_state.chat_history.append(("Agent", agent_message))

        tmp_file = return_temp_file()
        if tmp_file:
            st.session_state.download_ready = True
            st.session_state.temp_ppt_path = tmp_file

        # Clean up temporary file after processing
        if file_path:
            os.remove(file_path)
            del st.session_state.file_path  # Remove file_path from session state

    with st.sidebar:
        # File uploader for different document types
        st.markdown("""
        <style>
        .stButton > button {
        background-color: blue;
        color: white;
        padding: 10px 20px;
        border: none;
        border-radius: 5px;
        font-size: large;
        font-weight: bold;
        width: 135px;
        height: 47px;
        cursor: pointer;
        }

        .stButton > button:hover {
        background-color: lightyellow;
        color: black;
        }
                    
        /* Enabled Download button styling */
        div[data-testid="stDownloadButton"] button {
            background-color: blue;
            color: white;
            padding: 10px 20px;
            border: none;
            border-radius: 5px;
            font-size: large;
            font-weight: bold;
            width: 135px;
            height: 47px;
            cursor: pointer;
        }

        div[data-testid="stDownloadButton"] button:hover {
            background-color: lightyellow;
        }
        </style>""", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload Document", type=[
            "pdf", "xls", "xlsx", "jpg", "jpeg", "png"])

        submit_col, download_col = st.columns([1, 1])
        with submit_col:
            if st.button("Submit", icon="📩"):
                if uploaded_file:
                    file_path = os.path.join(
                        f"temp.{uploaded_file.name.split('.')[-1]}")
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    st.success(f"{file_path} Uploaded Successfully!")
                    st.session_state.file_path = file_path
                else:
                    st.error("Please upload a file before extraction.")
            
        with download_col:
            if st.session_state.get("download_ready") and os.path.exists(st.session_state.get("temp_ppt_path", "")):
                with open(st.session_state.temp_ppt_path, "rb") as ppt_file:
                    st.download_button(
                        label="⬇️ Download",
                        data=ppt_file,
                        file_name="extracted_presentation.pptx",
                        mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                        key="sidebar_download"
                    )
                # Cleanup after download (optional)
                os.remove(st.session_state.temp_ppt_path)
                st.session_state.download_ready = False
                st.session_state.temp_ppt_path = ""
            else:
                # Show disabled-looking button (non-functional)
                st.markdown("""
                <button disabled style='
                    background-color: tomato;
                    color: white;
                    padding: 10px 20px;
                    border: none;
                    border-radius: 5px;
                    font-size: 16px;
                    width: 135px;
                    height: 47px;
                    cursor: not-allowed;
                '>⬇️ Download</button>
                """, unsafe_allow_html=True)
        st.markdown("Model Capabilities")
        st.markdown("""
        - 📄 Document Extraction
        - 🔍 Query Processing
        - 🧠 Knowledge Enhancement
        - 🛠️ Tool Integration
        - 💡 Solution Design
        """)
        st.divider()

    # Display the chat history in a container
    with st.container(height=450):
        for speaker, message in st.session_state.chat_history:
            st.write(f"**{speaker}:** {message}")


if __name__ == "__main__":
    main()
