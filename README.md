# GKNU Software Chatbot V2

국립경국대학교 소프트웨어융합학과 웹 문서를 기반으로 답하는 RAG 챗봇. 기존 FastAPI + Groq + ChromaDB + `jhgan/ko-sroberta-multitask` 구성을 유지한다.

## 실행 (Windows PowerShell)

기존 저장소를 백업한 뒤 이 프로젝트 파일을 복사한다. `chroma_db_gknu`는 기존 폴더를 그대로 보존한다. Chroma 버전 업그레이드가 기존 SQLite DB를 변경할 수 있으므로 DB도 별도 백업한다. 가능하면 기존 환경의 `pip freeze`를 먼저 저장한다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

`.env`에 Groq API 키를 입력한다. 기본 모델은 `openai/gpt-oss-20b` (Groq에서 실행). 기존 Llama 모델은 일반 서비스 종료 안내가 있으므로 교체했다. 기존 DB의 컬렉션 이름은 원본 코드의 LangChain 기본값 `langchain`으로 가정한다. 실제 이름이 다르면 `CHROMA_COLLECTION`을 수정한다. `EMBEDDING_MODEL`은 DB 생성 당시와 동일해야 한다. 구형 DB의 모델 이름은 메타데이터에 없을 수 있어 차원 검사만으로 동일 모델을 증명할 수 없다.

```powershell
python GKNU_chatbot.py
# 또는
uvicorn GKNU_chatbot:app --host 127.0.0.1 --port 8000
```

- http://127.0.0.1:8000/ : 간단한 테스트 채팅 화면
- http://127.0.0.1:8000/docs : Swagger
- http://127.0.0.1:8000/health : 초기화 후 상태

기존 DB가 없거나 재구축이 필요한 경우에만 실행:

```powershell
python build_db.py --output chroma_db_gknu_new --max-pages 200
```

성공하면 `.env`의 `CHROMA_DB_PATH=chroma_db_gknu_new`로 바꾸고 서버를 재시작한다. 기존 폴더를 덮어쓰지 않는다. 사이트 이용 정책 및 크롤링 허용 여부를 먼저 확인한다. 크롤러는 정적 HTML 중심이며 첨부 PDF, 동적 페이지, 로그인 자료를 별도 처리하지 않는다. 크롤링 실패로 일부 데이터만 수집될 수 있으므로 검토 후 사용한다. 새 DB 빌드가 중단되면 부분 DB가 남을 수 있으므로 해당 폴더를 사용하기 전 확인한다.

## API

기존 요청 규격 유지:

```json
{"question":"수강신청은 어떻게 하나요?","history":[{"role":"user","content":"학과 관련 질문"},{"role":"assistant","content":"이전 답변"}]}
```

`POST /api/chat`: UTF-8 raw text 스트리밍. 기존 프론트엔드의 `fetch()` + `ReadableStream` 방식과 호환하도록 기본 설정했으며 Content-Type은 잘못된 SSE 대신 `text/plain`으로 교정했다. 검색 참고 자료를 마지막에 붙인다. 기존 클라이언트가 Content-Type을 검사한다면 수정해야 한다.

`POST /api/chat?format=sse`: 표준 SSE 프레이밍을 쓰는 POST 스트리밍. 이벤트는 `token` (`{"text":"..."}`), `sources` (검색 문서 목록), `error` (`{"message":"..."}`), `done` (`{}`). POST이므로 브라우저의 기본 EventSource 대신 fetch 스트림을 사용한다. `index.html`에 예제가 포함되어 있다. HTTP 응답 헤더 전송 이후 오류는 스트림 이벤트로 전달한다.

## 검색 및 평가

- `SEARCH_MODE=vector|bm25|hybrid`: 벡터 / 한국어 단어 및 문자 bigram BM25 / RRF 결합.
- `SEARCH_CANDIDATES=12`, `TOP_K=4`: 모드별 후보 수와 최종 문서 수.
- 최근 대화 중 이전 사용자 질문을 짧은 후속 질문에 붙이는 규칙 기반 검색 보완. 새로운 짧은 질문에도 문맥이 섞일 수 있으며, LLM 기반 질의 재작성은 후속 개선 사항이다.
- 검색 자료가 없으면 LLM 호출 없이 안내 문구를 반환한다. 관련성이 낮은 검색 결과를 자동 판별하거나 답변의 사실성을 검증하는 기능은 아직 없으며, 자료가 부족할 때 거절하도록 프롬프트에 지시한다. 인용 번호 및 근거 일치 여부 역시 검증되지 않는다. 검색 참고 자료 목록은 실제 인용을 보장하지 않는다.

평가용 JSONL을 직접 작성한다. 질문별 정답 페이지는 실제 학과 홈페이지와 DB에서 확인해야 한다. 아래는 형식 예시이며 실제 정답 URL이 아니다.

```json
{"question":"졸업 요건이 무엇인가요?","expected_sources":["https://software.gknu.ac.kr/실제-정답-페이지"]}
```

```powershell
python evaluate.py eval.jsonl --k 4
pip install -r requirements-dev.txt
python -m pytest -q
```

`evaluate.py`는 정답 URL 기준 Recall@K, 첫 관련 청크의 MRR, 평균 검색 시간을 계산한다. 생성 답변의 정확도는 측정하지 않는다. 검색 성능 수치는 실제 평가 전까지 미확정이다.

## 운영 전 점검

- API 키를 GitHub에 올리지 않는다. 이미 노출한 키는 폐기·재발급한다.
- 로컬 개발용 구성이다. 공개 배포 전 인증, 요청 크기 제한, 사용자별 rate limit, HTTPS, 로그/개인정보 정책을 추가한다. CORS는 인증 수단이 아니다. 동시 실행 제한은 프로세스 단위이며 대기열 제한이 아니다.
- 사용자의 질문과 최근 대화, 검색 문서가 외부 Groq API에 전송된다. 민감한 정보는 입력하지 않는다.
- 프롬프트 인젝션 방어 지시는 완전한 공격 방어를 보장하지 않는다.
- BM25 인덱스는 시작 시 메모리에 구축되므로 DB가 변경되면 재시작한다. 데이터가 커지면 별도 인덱스 서버 등을 고려한다.
- 기존 DB가 Git으로 추적 중이면 `.gitignore`만으로 추적이 해제되지 않는다. 원본 데이터·공유 방법을 먼저 확보하고 필요할 때만 `git rm -r --cached chroma_db_gknu/`를 수행한다. 과거 커밋의 데이터는 별도로 남는다.

## 협업 예시

`feature/retrieval` (검색·평가) / `feature/frontend` (UI·API 연동)로 브랜치를 나눠 Pull Request로 병합한다. 프로젝트 루트의 `GKNU_chatbot.py`는 실행 진입점으로 유지한다.

## 테스트 범위

제작 환경에서 FastAPI/Pydantic 및 순수 Python 단위 테스트를 수행했다. 실제 Groq API, ChromaDB 로딩, 임베딩 다운로드, 학과 사이트 크롤링 및 브라우저 동작은 검증하지 않았다. requirements는 버전 범위 예시이며 전체 의존성 설치 및 lockfile 생성은 실제 개발 환경에서 검증해야 한다.

참고: https://console.groq.com/docs/deprecations , https://reference.langchain.com/python/langchain-chroma/vectorstores/Chroma
