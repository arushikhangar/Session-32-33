from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vectorstore = Chroma(
    persist_directory="chroma-db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_type="mmr"
)

question = "Where is TechNova Solutions headquartered?"

retrieved_docs = retriever.invoke(question)

print("Retrieved Documents:")

for i, doc in enumerate(retrieved_docs):
    print(f"Document {i + 1} ---")
    print(doc.page_content)
