import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from urllib.parse import urlsplit

@dataclass(frozen=True)
class Passage:
    text: str
    source: str = ''
    title: str = ''

    @property
    def domain(self):
        return source_domain(self.source)

    @property
    def key(self):
        return sha256((self.source + '\0' + self.text).encode()).hexdigest()

def safe_source(value):
    try:
        u = urlsplit(str(value))
        if u.scheme in ('https', 'http') and u.hostname in {'software.gknu.ac.kr', 'sw.gknu.ac.kr', 'www.gknu.ac.kr'} and not u.username and not u.password and u.port in (None, 80, 443):
            return str(value)
    except ValueError:
        pass
    return ''

def source_domain(url):
    source = safe_source(url)
    if not source:
        return ''
    return 'university' if urlsplit(source).hostname == 'www.gknu.ac.kr' else 'department'


def preferred_domain(query):
    if re.search(r'졸업(?!작품)|장학', query):
        return ''
    if re.search(r'학과|소프트웨어|교수|연구실|동아리|영상셀|보안셀|모바일셀|그래픽셀|VISION|전공과목|졸업작품', query, re.I):
        return 'department'
    if re.search(r'졸업|장학|교육과정', query):
        return ''
    if re.search(r'기숙사|생활관|통학|휴학|복학|등록금|수강신청|캠퍼스|대학 연혁|학교.*(연혁|소개)|도서관|학사일정|증명서', query):
        return 'university'
    return 'department'


def passage(text, metadata):
    m = metadata or {}
    return Passage(str(text or '').strip(), safe_source(m.get('source', '')), str(m.get('title', '') or ''))

def tokenize(text):
    # Korean character bigrams help with particles and compound nouns.
    words = re.findall(r'[가-힣]+|[a-zA-Z0-9]+', text.lower())
    tokens = []
    for word in words:
        tokens.append(word)
        if re.fullmatch(r'[가-힣]+', word):
            tokens.extend('ko:' + word[i:i+2] for i in range(len(word)-1))
    return tokens

class BM25:
    def __init__(self, passages):
        self.docs = list({p.key:p for p in passages if p.text}.values())
        self.tf = [Counter(tokenize(p.text)) for p in self.docs]
        self.lengths = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.lengths) / max(1, len(self.docs)) or 1
        self.postings = defaultdict(list)
        for i, counts in enumerate(self.tf):
            for term, count in counts.items():
                self.postings[term].append((i, count))

    def search(self, query, k):
        scores = defaultdict(float)
        for term in set(tokenize(query)):
            posting = self.postings.get(term, [])
            df = len(posting)
            if not df:
                continue
            idf = math.log1p((len(self.docs)-df+0.5)/(df+0.5))
            for i, f in posting:
                norm = 1.5 * (0.25 + 0.75*self.lengths[i]/self.avg)
                scores[i] += idf * f * 2.5 / (f+norm)
        return [self.docs[i] for i in sorted(scores, key=lambda i: (-scores[i], i))[:k]]

def rrf(rankings, k, constant=60, preferred=""):
    scores, docs = defaultdict(float), {}
    for ranking in rankings:
        seen = set()
        for rank, p in enumerate(ranking, 1):
            if p.key in seen:
                continue
            seen.add(p.key)
            docs[p.key] = p
            scores[p.key] += 1/(constant+rank)
    return [docs[key] for key in sorted(scores, key=lambda key: -scores[key] * (1.10 if preferred and docs[key].domain == preferred else 1.0))[:k]]

def make_query(question, history):
    """Conservative heuristic, no extra LLM request. Not a coreference resolver."""
    q = ' '.join(question.split())
    followup = len(q) <= 25 or bool(re.match(r'^(그럼|그러면|그건|그거|거기|그리고|또|이건|해당|언제|어디)', q))
    if followup:
        previous = next((m.content for m in reversed(history) if m.role == 'user'), '')
        if previous:
            return previous[:250] + ' ' + q
    return q

class Retriever:
    def __init__(self, store, count, settings):
        self.store, self.count, self.settings = store, count, settings
        self.bm25 = None
        if settings.search_mode != 'vector':
            docs = []
            for offset in range(0, count, 500):
                batch = store.get(limit=500, offset=offset, include=['documents','metadatas'])
                docs.extend(passage(t, m) for t,m in zip(batch['documents'], batch['metadatas']))
            self.bm25 = BM25(docs)

    def search(self, query, mode=None, k=None):
        mode = mode or self.settings.search_mode
        k = k or self.settings.top_k
        candidates = min(self.count, max(k, self.settings.candidates))
        rankings = []
        if mode in ('vector','hybrid'):
            result = self.store.similarity_search(query, k=candidates)
            rankings.append([passage(d.page_content,d.metadata) for d in result if d.page_content.strip()])
        if mode in ('bm25','hybrid'):
            if self.bm25 is None:
                raise ValueError('BM25 index not initialized; set SEARCH_MODE=hybrid')
            rankings.append(self.bm25.search(query, candidates))
        preferred = preferred_domain(query)
        return rrf(rankings, k, preferred=preferred)
