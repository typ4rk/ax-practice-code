
# RAG (RetrieveAndGenerate)
## Index LangChain documentation [[url]](https://docs.langchain.com/oss/python/deepagents/rag#index-langchain-documentation)

Indexing commonly works in four steps:
- Load: Load your data sources into Document objects.
- Split: Use text splitters to break large Documents into smaller chunks. This is useful both for indexing data and passing it to a model, as large chunks are harder to search over and either do not fit in a model’s finite context window or use more tokens than necessary.
- Embed: Embeddings models convert each chunk into a numeric vector that captures its meaning, enabling similarity search over your content.
- Store: Use a VectorStore to index chunks and their embeddings for retrieval.

![indexing step](https://mintcdn.com/langchain-5e9cc07a/I6RpA28iE233vhYX/images/rag_indexing.png?w=1100&fit=max&auto=format&n=I6RpA28iE233vhYX&q=85&s=675f55e100bab5e2904d27db01775ccc)

## Agent searches this index at run time [[url]](https://docs.langchain.com/oss/python/deepagents/rag#store-chunks-and-embeddings-in-vectorstore)
The next step is to build a Agent that searches this index at run time, offloads retrieved chunks to the filesystem, and delegates analysis to subagents. See Build the agent. To think of it in RAG terms:
- Retrieve: Given a user input, relevant splits are retrieved from storage using a Retriever.
- Generate: A model produces an answer using a prompt that includes both the question and the retrieved data.

![next step](https://mintcdn.com/langchain-5e9cc07a/I6RpA28iE233vhYX/images/rag_retrieval_generation.png?w=1100&fit=max&auto=format&n=I6RpA28iE233vhYX&q=85&s=d390a6a758e688ec36352d30b22249b0)


## References
### Chunking strategy [[url]](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-chunking.html)
