from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()

model = init_chat_model(
    "openai/gpt-oss-120b",
    model_provider="groq"
)

template = ChatPromptTemplate.from_messages(
        [
            ("system" , "You are a helpful AI assistant."),
            ("human" , "{user_input}")
        ]  
    )

while True:

    user_input = input("User : ")

    if user_input.lower() == "exit":
        print("Exited")
        break

    prompt = template.format_messages(user_input=input)

    response = model.invoke(prompt)
            
    print("AI Response : ", response.content)