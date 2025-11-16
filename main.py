from pipeline.rag_pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.initialize()

while True:
    query = input("Query: ")
    if query.lower() in ['exit', 'quit']:
        break
    response = pipeline.query(query)
    print(f"Answer: {response.response}")
    print(f"Sources: {len(response.sources)}")




