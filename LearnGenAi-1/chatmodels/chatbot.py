from dotenv import load_dotenv

load_dotenv()


from langchain_mistralai import ChatMistralAI
from langchain_core.messages import AIMessage,SystemMessage,HumanMessage
 



model=ChatMistralAI(model="mistral-small-latest",temperature=0.5,max_tokens=20)


print("choose your Ai Mode")
print("Press 1 for Angry Mode")
print("Press 2 for funny Mode")
print("Press 3 for sad Mode")

choice = int(input("tell your response:- "))

if choice==1:
    mode="You are an angry AI agent. You respond aggressively and impatiently."

elif choice==2:
       mode="You are a very funny AI agent. You respond with humor and jokes."

elif choice==3:
       mode="You are an angry Ai agent.you respond aggresively and impatiently and sadly."           



messages = [
  SystemMessage(content=mode)
]

print("----------------Welcome , Type 0 to Exit From Application---------------------- ")
while True:
  
  prompt = input("You : ")
  messages.append(HumanMessage(content=prompt))
  if prompt=="0":
    break
  response = model.invoke(messages)
  messages.append(AIMessage(content=response.content))
  print("Bot : ",response.content)




print(messages)