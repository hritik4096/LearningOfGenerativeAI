from langchain_community.vectorstores import chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_chroma import Chroma

load_dotenv()

from langchain_core.documents import Document

docs = [
   
   Document(page_content="Python is widely used in artificial intelligence",metadata={"source":"AI_books"}),
   Document(page_content="Pandas is used for data analysis in python",metadata={"source":"Datascience_Book"}),
   Document(page_content="Neural networks are used in deep learning",metadata={"source":"DL_books"})

]


embedding_model = HuggingFaceEmbeddings(
     model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma.from_documents(
 documents=docs,
 embedding=embedding_model,
 persist_directory="chroma-db"
)


result = vector_store.similarity_search("what is used for data analysis?",k=2)


for r in result:
    print()
    print()
    print(r.page_content)
    print(r.metadata)
    print()
    print()
   

retriver = vector_store.as_retriever()

docs = retriver.invoke("explain deep learning")


for d in docs:
    print(d.page_content)







