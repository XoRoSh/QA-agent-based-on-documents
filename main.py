import os 


from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.runnables.config import P
from langchain_ollama import ChatOllama, OllamaEmbeddings 
from langchain_pinecone import PineconeVectorStore


load_dotenv()

print("Initializing components...")

embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="gemma3:latest")
 
vectorstore = PineconeVectorStore(
index_name=os.environ["INDEX_NAME"], embedding=embeddings
)

retriever= vectorstore.as_retriever(search_kwargs={"k":3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
    {context}
    Question: {question} 
    Provide a detailed answer:"""
)

def create_retrieval_chain_with_lcel(): 
    retrieval_chain = (
        RunnablePassthrough.assign(context=itemgetter("question") | retriever | format_docs)
        | prompt_template 
        | llm 
        | StrOutputParser()
    )
    return retrieval_chain



def retrieval_chain_without_lcel(query: str): 
    docs = retriever.invoke(query)

    context = format_docs(docs)
    messages = prompt_template.format_messages(context=context, question=query)

    response = llm.invoke(messages)

    return response.content


def format_docs(docs): 
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

if __name__ == "__main__": 
    print("Retrieving...")

    query = "what is an index"

    # Without RAG
    # res_raw = llm.invoke([HumanMessage(content=query)])


    # WIthtout LCEL
    res_raw = retrieval_chain_without_lcel(query)

    #With LCEL 
    retrieval_chain = create_retrieval_chain_with_lcel()
    res_raw = retrieval_chain.invoke({"question": query})
    print("\nAnswer:")
    print(res_raw)