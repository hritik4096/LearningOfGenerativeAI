from langchain_huggingface import HuggingFaceEmbeddings


embedding = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

texts = [
    "Hello This is Hritik Mishra",
    "Hello Your name is Gen",
    "And you all are very Beautiful"
]

 
vector = embedding.embed_documents(texts)


print(vector)