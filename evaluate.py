"""Evaluate URL-level retrieval on manually labeled JSONL queries."""
import argparse
import json
import time
from pathlib import Path
from statistics import mean
from chatbot.config import Settings
from chatbot.database import load_retriever

def metrics(found, relevant):
    relevant = set(relevant)
    if not relevant:
        raise ValueError('expected_sources must not be empty')
    recall = len(set(found)&relevant)/len(relevant)
    rr = next((1/i for i,url in enumerate(found,1) if url in relevant),0.0)
    return recall,rr

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path)
    p.add_argument('--k',type=int,default=4)
    args=p.parse_args()
    if not 1<=args.k<=50:
        p.error('--k must be 1..50')
    rows=[json.loads(line) for line in args.dataset.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        p.error('Add manually verified questions and expected URLs first.')
    settings=Settings.from_env()
    if settings.search_mode!='hybrid':
        p.error('Set SEARCH_MODE=hybrid for comparison.')
    retriever=load_retriever(settings)
    for mode in ('vector','bm25','hybrid'):
        recalls,rrs,times=[],[],[]
        for row in rows:
            start=time.perf_counter()
            docs=retriever.search(row['question'],mode=mode,k=args.k)
            times.append((time.perf_counter()-start)*1000)
            # Rank is chunk rank; repeated URLs occupy their original positions.
            a,b=metrics([d.source for d in docs],row['expected_sources'])
            recalls.append(a); rrs.append(b)
        print(json.dumps({'mode':mode,'n':len(rows),'k':args.k,'recall':mean(recalls),'mrr':mean(rrs),'mean_ms':mean(times)},ensure_ascii=False))
if __name__=='__main__':
    main()
