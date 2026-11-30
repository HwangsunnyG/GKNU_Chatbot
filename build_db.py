"""Build a new dual-domain DB; never overwrite a previous DB."""
import argparse
from collections import deque, Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import sleep
from urllib.parse import urljoin, urlsplit, urldefrag, parse_qs
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup
from chatbot.config import Settings, ROOT
from chatbot.retrieval import safe_source, source_domain

UNIVERSITY = 'https://www.gknu.ac.kr'
DEPARTMENT = 'https://sw.gknu.ac.kr/'
# Public university information pages, verified against official navigation.
UNIVERSITY_URLS = [UNIVERSITY + '/main/html.do?menu_idx=' + str(i) for i in
                   (14, 84, 662, 619, 620, 134, 151, 678, 646, 281, 117, 238, 178, 322)]
UNIVERSITY_URLS += [UNIVERSITY + p for p in (
    '/main/module/dept/index.do?menu_idx=628',
    '/main/module/campus/index.do?menu_idx=626',
    '/main/module/schedule/index.do?category1=101&menu_idx=300',
)]
DEPARTMENT_URLS = [DEPARTMENT] + [urljoin(DEPARTMENT, x) for x in (
    'intro/departintro', 'admission/award_system',
    'module/prof/list.php?mid=/intro/professor&prcode=professor',
    'module/subject/list.php?mid=/intro/curriculum/hakbu&sbcode=curriculum',
    'module/etc/map/view.php?mid=/intro/map',
    'module/bbs/list.php?mid=/notice/mm_notice/ai',
    'module/bbs/list.php?mid=/admission/ipsi_faq',
    'module/bbs/list.php?mid=/notice/gradu_archive',
    'module/bbs/list.php?mid=/cell/vision_ai_lab',
    'module/bbs/list.php?mid=/cell/security',
)]
AGENT = 'GKNUChatbotEducationalCrawler/2.1'

def department_link(url):
    if source_domain(url) != 'department':
        return False
    u = urlsplit(url)
    path = u.path.rstrip('/') or '/'
    q = parse_qs(u.query)
    if any(k.lower() in {'action','mode','search','searchword','keyword'} for k in q):
        return False
    if path == '/':
        return not u.query
    if path.startswith(('/intro/', '/admission/', '/graduate/', '/grad/', '/notice/', '/cell/', '/community/', '/senior/')) and not path.endswith(('.php','.pdf','.zip','.hwp')):
        return not u.query
    return path in {'/module/bbs/list.php','/module/bbs/view.php','/module/prof/list.php', '/module/prof/view.php','/module/subject/list.php','/module/etc/map/view.php'} and bool(q.get('mid'))

def extract(html):
    soup = BeautifulSoup(html, 'html.parser')
    links = [a.get('href') for a in soup.find_all('a', href=True)]
    title = soup.title.get_text(' ', strip=True) if soup.title else ''
    for element in soup.select('script, style, nav, footer, header, noscript, iframe, #header, #footer, #gnb, .gnb, .lnb'):
        if element.parent is not None:
            element.decompose()
    content = soup.select_one('main, #contents, #content, #sub_content, #subContents, .sub_contents') or soup.body or soup
    return title, content.get_text('\n', strip=True), links

class Crawler:
    def __init__(self):
        import requests
        self.session = requests.Session()
        self.session.headers['User-Agent'] = AGENT
        self.robots = {}

    def fetch(self, url, robots=False):
        for _ in range(6):
            if not safe_source(url) or (not robots and not self.allowed(url)):
                return None
            sleep(0.6)
            try:
                response = self.session.get(url, timeout=15, allow_redirects=False)
            except Exception as exc:
                print(f'Skip {url}: {type(exc).__name__}')
                return None
            if response.is_redirect:
                url = urljoin(url, response.headers.get('Location', ''))
                continue
            return response
        return None

    def allowed(self, url):
        u = urlsplit(url)
        origin = f'{u.scheme}://{u.netloc}'
        if origin not in self.robots:
            r = self.fetch(origin + '/robots.txt', robots=True)
            if r is None or r.status_code not in (200, 404, 410):
                self.robots[origin] = False
            else:
                rp = RobotFileParser()
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
                self.robots[origin] = rp
        rp = self.robots[origin]
        return bool(rp and rp.can_fetch(AGENT, url))

    def crawl(self, seeds, domain, max_pages, expand):
        from langchain_core.documents import Document
        queue, seen, docs = deque((u,0) for u in seeds), set(), []
        final_seen = set()
        while queue and len(seen) < max_pages:
            url, depth = queue.popleft()
            if url in seen:
                continue
            seen.add(url)
            response = self.fetch(url)
            if response is None or response.status_code != 200 or source_domain(response.url) != domain:
                continue
            if 'html' not in response.headers.get('Content-Type','').lower():
                continue
            if response.url in final_seen:
                continue
            final_seen.add(response.url)
            title, body, links = extract(response.text)
            if len(body) >= 80:
                docs.append(Document(page_content=body, metadata={
                    'source': response.url, 'domain':domain, 'title':title,
                    'crawled_at':datetime.now(timezone.utc).isoformat()}))
            if expand and depth < 3:
                for href in links:
                    target = urldefrag(urljoin(response.url,href))[0]
                    if target not in seen and department_link(target) and len(queue) < max_pages * 8:
                        queue.append((target,depth+1))
        print(f'{domain}: {len(docs)} pages collected ({len(seen)} attempted)')
        return docs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('chroma_db_gknu_dual'))
    parser.add_argument('--max-pages',type=int,default=200,help='Maximum department URLs attempted')
    args = parser.parse_args()
    if not 1<=args.max_pages<=1000:
        parser.error('--max-pages must be 1..1000')
    settings = Settings.from_env()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if output.exists():
        parser.error('Output exists. Choose a new directory; existing DB is preserved.')
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_chroma import Chroma
    from chatbot.database import load_embeddings
    crawler = Crawler()
    dept = crawler.crawl(DEPARTMENT_URLS, 'department', args.max_pages, True)
    uni = crawler.crawl(UNIVERSITY_URLS, 'university', len(UNIVERSITY_URLS), False)
    if not dept or not uni:
        raise RuntimeError('One source yielded no pages. Check crawl permissions/network before building.')
    splits = RecursiveCharacterTextSplitter(chunk_size=600,chunk_overlap=100).split_documents(dept + uni)
    unique = {sha256((d.metadata['source']+'\0'+d.page_content).encode()).hexdigest():d for d in splits}
    output.mkdir(parents=True,exist_ok=False)
    db = Chroma(collection_name=settings.collection,persist_directory=str(output),
        embedding_function=load_embeddings(settings),collection_metadata={'embedding_model':settings.embedding_model})
    items = list(unique.items())
    for start in range(0,len(items),64):
        batch = items[start:start+64]
        db.add_documents([d for _,d in batch],ids=[key for key,_ in batch])
    print(f'Built {len(items)} chunks: {dict(Counter(d.metadata["domain"] for d in unique.values()))}')
    print(f'DB path: {output}')

if __name__ == '__main__':
    main()
