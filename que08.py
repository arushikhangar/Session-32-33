from langchain_core.prompts import ChatPromptTemplate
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
    search_type="mmr",
    search_kwargs={"k": 3}
)


template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Answer the question using ONLY the provided context."
                "If the answer is not found in the context, say: I could not find the answer."
                "Do not use any outside knowledge."
                "Context: {context}"),
    ("human", "{question}")
])

question = "Where is TechNova Solutions headquartered?"

context = retriever.invoke(question)

prompt = template.invoke({
    "context": context,
    "question": question
})

print("RAG Prompt:")
print(prompt)
