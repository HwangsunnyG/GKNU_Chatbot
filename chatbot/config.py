from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')

def bounded(name, default, low, high):
    value = int(os.getenv(name, str(default)))
    if not low <= value <= high:
        raise ValueError(f'{name}: expected {low}..{high}')
    return value

@dataclass(frozen=True)
class Settings:
    db_path: Path
    collection: str
    embedding_model: str
    device: str
    groq_model: str
    api_key: str
    search_mode: str
    top_k: int
    candidates: int
    origins: tuple[str, ...]
    max_concurrent: int

    @classmethod
    def from_env(cls):
        path = Path(os.getenv('CHROMA_DB_PATH', 'chroma_db_gknu'))
        mode = os.getenv('SEARCH_MODE', 'hybrid').lower()
        if mode not in {'vector', 'bm25', 'hybrid'}:
            raise ValueError('SEARCH_MODE must be vector, bm25 or hybrid')
        k = bounded('TOP_K', 4, 1, 10)
        return cls(
            db_path=path if path.is_absolute() else ROOT / path,
            collection=os.getenv('CHROMA_COLLECTION', 'langchain'),
            embedding_model=os.getenv('EMBEDDING_MODEL', 'jhgan/ko-sroberta-multitask'),
            device=os.getenv('EMBEDDING_DEVICE', 'cpu'),
            groq_model=os.getenv('GROQ_MODEL', 'openai/gpt-oss-20b'),
            api_key=os.getenv('GROQ_API_KEY', '').strip(),
            search_mode=mode, top_k=k,
            candidates=max(k, bounded('SEARCH_CANDIDATES', 12, 1, 50)),
            origins=tuple(x.strip() for x in os.getenv('CORS_ORIGINS', 'http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173').split(',') if x.strip()),
            max_concurrent=bounded('MAX_CONCURRENT', 4, 1, 32),
        )
