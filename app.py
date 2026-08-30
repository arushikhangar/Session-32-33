from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()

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


model = init_chat_model(
    "groq:openai/gpt-oss-120b"
)

template = ChatPromptTemplate.from_messages([
    ("system", """You are a GPY College Rules Assistant. Answer the user's question ONLY using the information provided
                in the GPY College knowledge base. Do not use outside knowledge. Do not make up or assume information.
                If the answer is not available in the provided context, respond exactly: "I could not find the answer in the college knowledge base." Keep your answers clear and concise.
                GPY College Knowledge Base: {context} """),
    ("human", "{question}")
])

def ask_question(question):

    context = retriever.invoke(question)

    prompt = template.invoke({
        "context": context,
        "question": question
    })

    response = model.invoke(prompt)
    return response.content


print("College RAG Chatbot")
while True:

    question = input("You: ")

    if question.lower() == "exit":
        print("Exited")
        break

    answer = ask_question(question)

    print("Bot:", answer)
