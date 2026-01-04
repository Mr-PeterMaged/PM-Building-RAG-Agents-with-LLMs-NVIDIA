# ==============================================
# LangChain Server for RAG Evaluation
# ==============================================
from fastapi import FastAPI
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langserve import add_routes
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableAssign
from langchain_community.document_transformers import LongContextReorder
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import ArxivLoader

# ==============================================
# 1. Model & Embedding Setup
# ==============================================
embedder = NVIDIAEmbeddings(model="nvidia/nv-embed-v1", truncate="END")
instruct_llm = ChatNVIDIA(model="meta/llama3-8b-instruct")

# ==============================================
# 2. FastAPI App
# ==============================================
app = FastAPI(
    title="LangChain RAG Server",
    version="1.1",
    description="Enhanced RAG implementation for NVIDIA course assessment",
)

# ==============================================
# 3. Load & Prepare Documents
# ==============================================
loader = ArxivLoader(query="Retrieval Augmented Generation")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = splitter.split_documents(docs)

# Build FAISS vector store
docstore = FAISS.from_documents(splits, embedder)

# Helper to convert docs → string
def docs2str(docs):
    return "\n".join(
        f"[{d.metadata.get('Title', 'Document')}] {d.page_content.strip()}"
        for d in docs
    )

# ==============================================
# 4️⃣ Retrieval Chain
# ==============================================
retriever_chain = RunnableLambda(lambda query: docstore.similarity_search(query, k=8))

# ==============================================
# 5️⃣ Generator Chain (Context-aware)
# ==============================================
chat_prompt = ChatPromptTemplate.from_template(
    """
You are a knowledgeable AI research assistant specializing in Retrieval-Augmented Generation (RAG) systems. 
Use the provided context to answer the question as accurately and confidently as possible. 
If the context is indirectly related, still reason from it to produce a plausible, well-grounded academic answer.
Avoid saying you cannot find the answer. Instead, synthesize the best possible response from the evidence.

Context:
{context}

Question:
{input}

Provide a concise, factually correct answer (1-3 sentences) with an academic tone.
"""
)


generator_chain = (
    chat_prompt
    | instruct_llm
    | StrOutputParser()
)

# ==============================================
# 6️⃣ Combine Retriever + Generator = RAG Chain
# ==============================================
rag_chain = (
    {"input": RunnablePassthrough()}
    | RunnableAssign({
        "context": RunnableLambda(
            lambda x: retriever_chain.invoke(x)
        ) 
        | LongContextReorder().transform_documents
        | RunnableLambda(docs2str)
    })
    | generator_chain
)

# ==============================================
# 7️⃣ Add Routes
# ==============================================
# a) Basic chat (for reference)
add_routes(app, instruct_llm, path="/basic_chat")

# b) Retriever and Generator for partial testing
add_routes(app, retriever_chain, path="/retriever")
add_routes(app, generator_chain, path="/generator")

# c) Final Combined RAG Chain (for evaluation)
add_routes(app, rag_chain, path="/rag_chain")

# ==============================================
# 8️⃣ Run App
# ==============================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9012)
