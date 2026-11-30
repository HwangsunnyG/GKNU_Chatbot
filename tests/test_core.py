from types import SimpleNamespace
import asyncio
from chatbot.retrieval import Passage,BM25,rrf,safe_source,make_query
from chatbot.engine import Engine,encode_event,stream_response
from evaluate import metrics

def test_bm25():
    a=Passage('수강신청 기간 안내'); b=Passage('학과 교수 연구실')
    assert BM25([b,a]).search('수강신청은',4)[0]==a
    assert BM25([a,b]).search('zzzz',4)==[]

def test_rrf():
    a,b,c=[Passage(x) for x in 'abc']
    assert rrf([[a,b],[c,b]],3)[0]==b
    assert len(rrf([[a,a],[a]],3))==1

def test_urls():
    assert safe_source('https://software.gknu.ac.kr/a')
    assert not safe_source('https://software.gknu.ac.kr.evil.com/a')
    assert not safe_source('javascript:alert(1)')

def test_history():
    h=[SimpleNamespace(role='user',content='졸업 요건'),SimpleNamespace(role='assistant',content='답변')]
    assert make_query('그럼 언제?',h)=='졸업 요건 그럼 언제?'

def test_metrics():
    assert metrics(['x','a','a'],['a','b'])==(0.5,0.5)

def test_stream():
    class Empty:
        def search(self,q):return []
    async def run():
        engine=Engine(Empty(),None)
        chunks=[x async for x in stream_response(engine,'질문',[],'sse')]
        assert 'event: token' in chunks[0] and 'event: done' in chunks[-1]
        assert encode_event('token',{'text':'a\nb'}).endswith('\n\n')
    asyncio.run(run())

def test_api():
    from fastapi.testclient import TestClient
    from GKNU_chatbot import create_app
    class Empty:
        def search(self,q):return []
    with TestClient(create_app(engine_factory=lambda:Engine(Empty(),None))) as c:
        assert c.get('/health').status_code==200
        assert c.get('/').status_code==200
        assert c.post('/api/chat',json={'question':' '}).status_code==422
        assert c.post('/api/chat',json={'question':'질문','history':[{'role':'system','content':'x'}]}).status_code==422
        r=c.post('/api/chat',json={'question':'질문'})
        assert r.status_code==200 and 'text/plain' in r.headers['content-type']
        assert '확인이 어렵습니다' in r.text
        r=c.post('/api/chat?format=sse',json={'question':'질문'})
        assert 'event: done' in r.text

def test_generation_and_sources(monkeypatch):
    import chatbot.engine as mod
    p=Passage('학과 정보','https://software.gknu.ac.kr/a','안내')
    class Search:
        def search(self,q):return [p]
    class FakeLLM:
        async def astream(self,messages):
            yield SimpleNamespace(content='답변 [1]')
            yield SimpleNamespace(content=[{'type':'reasoning','text':'숨김'},{'type':'text','text':' 완료'}])
    monkeypatch.setattr(mod,'build_messages',lambda *a:[])
    async def run():
        events=[e async for e in Engine(Search(),FakeLLM()).events('질문',[])]
        assert events[0]==('token',{'text':'답변 [1]'})
        assert events[1]==('token',{'text':' 완료'})
        assert events[2][1][0]['url']==p.source
        assert events[-1]==('done',{})
    asyncio.run(run())
