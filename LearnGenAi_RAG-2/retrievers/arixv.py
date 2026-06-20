from langchain_community.retrievers import ArxivRetriever

# create the retriever
retriever = ArxivRetriever(
    load_max_docs=2,
    load_all_available_meta=True
)

# query arxiv
docs = retriever.invoke("large language models")

# print results
for i, doc in enumerate(docs):
    print(f"\nResult {i+1}")

    # correct metadata keys for arxiv 1.4.8
    print("Title:", doc.metadata.get("title", "N/A"))
    print("Authors:", doc.metadata.get("authors", "N/A"))

    # summary / content
    print("Summary:", doc.page_content[:500])