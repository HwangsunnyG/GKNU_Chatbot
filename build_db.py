"""Explicit ingestion; never overwrite an existing DB directory."""
import argparse
from pathlib import Path
from itertools import islice
from hashlib import sha256
from datetime import datetime, timezone
from bs4 import BeautifulSoup
from chatbot.config import Settings, ROOT
from chatbot.retrieval import safe_source

URL = 'https://software.gknu.ac.kr/'

def extractor(html):
    soup = BeautifulSoup(html,'html.parser')
    for e in soup(['script','style','nav','footer','header','noscript']):
        e.decompose()
    main = soup.find('main') or soup.find('body') or soup
    return main.get_text(separator=' ',strip=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--max-pages',type=int,default=200)
    args = parser.parse_args()
    if not 1<=args.max_pages<=1000:
        parser.error('--max-pages must be 1..1000')
    settings = Settings.from_env()
    output = args.output or settings.db_path
    output = output if output.is_absolute() else ROOT/output
    if output.exists():
        parser.error('Output exists. Choose a new directory; existing DB is preserved.')
    from langchain_community.document_loaders import RecursiveUrlLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_chroma import Chroma
    from chatbot.database import load_embeddings
    # Fixed public domain, not user-supplied. Respect site's crawl policy and permissions.
    loader = RecursiveUrlLoader(url=URL,max_depth=4,extractor=extractor,
        prevent_outside=True,timeout=15,check_response_status=True,continue_on_failure=True,
        use_async=False)
    docs = []
    for d in islice(loader.lazy_load(),args.max_pages):
        if safe_source(d.metadata.get('source')) and len(d.page_content.strip())>=80:
            d.metadata = {'source':d.metadata['source'],'title':str(d.metadata.get('title') or ''),
                          'crawled_at':datetime.now(timezone.utc).isoformat()}
            docs.append(d)
    splits = RecursiveCharacterTextSplitter(chunk_size=600,chunk_overlap=100).split_documents(docs)
    unique = {}
    for d in splits:
        key = sha256((d.metadata['source']+'\0'+d.page_content).encode()).hexdigest()
        unique[key] = d
    if not unique:
        raise RuntimeError('No documents collected; check site and crawler.')
    output.mkdir(parents=True,exist_ok=False)
    db = Chroma(collection_name=settings.collection,persist_directory=str(output),
        embedding_function=load_embeddings(settings),
        collection_metadata={'embedding_model':settings.embedding_model})
    items = list(unique.items())
    for start in range(0,len(items),64):
        batch = items[start:start+64]
        db.add_documents([d for _,d in batch],ids=[key for key,_ in batch])
    print(f'Built {len(items)} chunks from {len(docs)} pages: {output}')

if __name__=='__main__':
    main()
