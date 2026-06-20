from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory="chroma-db",
    embedding_function=embedding_model
)


retriver = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)


llm = ChatMistralAI(model="mistral-small-latest")


#prompt template

prompt = ChatPromptTemplate.from_messages(
    [
        ("system","""you ar a helpful ai assistant
            use ONLY the provider context to answer the question.
         
         if the answer is not present in the context, 
         say:"I count not find the answer in the document."
         """),
         ("human",
            """Context:
            {context}

            Question: {question}

"""
          )
    ]
)

print("Rag System Created")

print("press 0 to exit")


while True:
    query=input("You : ")
    if query==0:
        break

    docs = retriver.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs] 
    )

    final_prompt = prompt.invoke(
        {
            "context":context,
            "question":query
        }
    )

    response = llm.invoke(final_prompt)
    print(f"\n AI : {response.content}")


# see app.py for UI