from retrieval import retrieve_documents, rerank_chunks

question = "how many days a week can employee do work from home?"

# Retrieve candidate chunks
retrieved_chunks = retrieve_documents(
    question,
    top_k=4
)

# Rerank candidate chunks
final_chunks = rerank_chunks(
    question,
    retrieved_chunks,
    top_n=3
)

# Send only reranked chunks to your LLM