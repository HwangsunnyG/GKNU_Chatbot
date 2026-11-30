import logging
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse
from chatbot.config import Settings, ROOT
from chatbot.schemas import ChatRequest
from chatbot.engine import Engine, stream_response

logging.basicConfig(level=logging.INFO)

def create_app(settings=None, engine_factory=None):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        if engine_factory is not None:
            app.state.engine = engine_factory()
        else:
            from langchain_groq import ChatGroq
            from chatbot.database import load_retriever
            if not settings.api_key:
                raise RuntimeError('Set GROQ_API_KEY in .env')
            retriever = load_retriever(settings)
            llm = ChatGroq(model=settings.groq_model, api_key=settings.api_key,
                           temperature=0.1, max_tokens=1024, timeout=45, max_retries=1)
            app.state.engine = Engine(retriever,llm,settings.max_concurrent)
        yield

    app = FastAPI(title='GKNU Software RAG Chatbot', version='2.0.0', lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.origins),
                       allow_credentials=False, allow_methods=['GET','POST'], allow_headers=['Content-Type'])

    @app.get('/', response_class=HTMLResponse)
    async def home():
        return (ROOT/'index.html').read_text(encoding='utf-8')

    @app.get('/health')
    async def health():
        return {'status':'ok','search_mode':settings.search_mode}

    @app.post('/api/chat')
    async def chat(payload: ChatRequest, request: Request, format: Literal['text','sse']='text'):
        question = payload.question.strip()
        if not question:
            raise HTTPException(422,'질문을 입력해 주세요.')
        if len(payload.history)>30:
            raise HTTPException(422,'대화 기록은 최대 30개입니다.')
        history = payload.history[-8:]
        return StreamingResponse(stream_response(request.app.state.engine,question,history,format),
            media_type='text/event-stream' if format=='sse' else 'text/plain',
            headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})
    return app

app = create_app()

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)
