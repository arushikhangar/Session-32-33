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

model = init_chat_model("groq:openai/gpt-oss-120b")


template = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful AI assistant. Answer the question using ONLY the provided context. 
                    If the answer is not found in the context, say:  "I could not find the answer."
                    Do not use outside knowledge. Context: {context} """),
        ("human", "{question}")
])

def ask_question(question):

    context = retriever.invoke(question)

    # Create augmented prompt
    prompt = template.invoke({
        "context": context,
        "question": question
    })

    response = model.invoke(prompt)

    return response.content

questions = [
    "Where is TechNova Solutions headquartered?",
    "What services does TechNova Solutions provide?",
    "Who is the CEO of TechNova Solutions?"
]

for question in questions:

    print("Question:", question)

    answer = ask_question(question)

    print("Answer:", answer)
