from chatbot.retrieval import Retriever

def load_embeddings(settings):
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=settings.embedding_model,
        model_kwargs={'device': settings.device})

def load_retriever(settings):
    import chromadb
    from langchain_chroma import Chroma
    if not (settings.db_path / 'chroma.sqlite3').is_file():
        raise RuntimeError('Chroma DB missing. Copy existing DB or run python build_db.py.')
    client = chromadb.PersistentClient(path=str(settings.db_path))
    collection = client.get_collection(settings.collection, embedding_function=None)
    count = collection.count()
    if not count:
        raise RuntimeError('Chroma collection is empty.')
    metadata = collection.metadata or {}
    known_model = metadata.get('embedding_model')
    if known_model and known_model != settings.embedding_model:
        raise RuntimeError('Configured embedding differs from DB metadata.')
    # Legacy collections do not record model identity. User must confirm compatibility.
    embeddings = load_embeddings(settings) if settings.search_mode != 'bm25' else None
    if embeddings is not None:
        sample = collection.get(limit=1, include=['embeddings'])['embeddings']
        if sample is not None and len(sample) and len(sample[0]) != len(embeddings.embed_query('차원 확인')):
            raise RuntimeError('Embedding dimension mismatch.')
    store = Chroma(client=client, collection_name=settings.collection,
                   embedding_function=embeddings, create_collection_if_not_exists=False)
    return Retriever(store, count, settings)
