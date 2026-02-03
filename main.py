from typing import Any, List
import streamlit as st
from backend.core import run_llm


def _format_sources(context_docs: List[Any]) -> List[str]:
    """Format source documents into a list of source strings."""
    return [
        str(meta.get("source") or "Unknown")
        for doc in (context_docs or [])
        if (meta := (getattr(doc, "metadata", None) or {})) is not None
    ]


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="LangChain RAG Q&A",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 LangChain RAG Q&A System")
    st.markdown("Ask questions about your documents using Retrieval Augmented Generation")
    
    # Initialize session state for chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message:
                with st.expander("📚 Sources"):
                    for source in message["sources"]:
                        st.markdown(f"- {source}")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get response from LLM
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = run_llm(prompt)
                    answer = result.get("answer", "I couldn't find an answer.")
                    source_docs = result.get("source_documents", [])
                    sources = _format_sources(source_docs)
                    
                    # Display answer
                    st.markdown(answer)
                    
                    # Display sources
                    if sources:
                        with st.expander("📚 Sources"):
                            for source in sources:
                                st.markdown(f"- {source}")
                    
                    # Add assistant message to chat history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                    
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This application uses:
        - **LangChain** for RAG pipeline
        - **Ollama** for embeddings and LLM
        - **Pinecone** for vector storage
        - **Streamlit** for the interface
        """)
        
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()


if __name__ == "__main__":
    main()

# Made with Bob
