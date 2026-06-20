from dotenv import load_dotenv

load_dotenv()

# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI
 


# model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
# model = ChatGroq( model="llama-3.3-70b-versatile")
model=ChatMistralAI(model="mistral-small-latest",temperature=0.5,max_tokens=20)

response = model.invoke("write a poem about python")

print(response.content)