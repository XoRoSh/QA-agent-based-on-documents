import os
from typing import Any, Dict, List
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()


def run_llm(query: str) -> Dict[str, Any]:
    """
    Run the LLM with the given query using RAG (Retrieval Augmented Generation).
    
    Args:
        query: The user's question
        
    Returns:
        Dictionary containing the answer and source documents
    """
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    llm = ChatOllama(model="gemma3:latest")
    
    vectorstore = PineconeVectorStore(
        index_name=os.environ["INDEX_NAME"], 
        embedding=embeddings
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    prompt_template = ChatPromptTemplate.from_template(
        """Answer the question based only on the following context:
        {context}
        
        Question: {question}
        Provide a detailed answer:"""
    )
    
    # Helper function to format documents
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Create the RAG chain using LCEL (LangChain Expression Language)
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )
    
    # Get the source documents
    source_docs = retriever.invoke(query)
    
    # Run the chain
    answer = rag_chain.invoke(query)
    
    return {
        "answer": answer,
        "source_documents": source_docs
    }

# Made with Bob
