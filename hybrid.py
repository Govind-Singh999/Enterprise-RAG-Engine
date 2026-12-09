"""Offline hybrid lexical retrieval: BM25 + character trigram cosine, fused by rank."""
import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path
from rag import Chunk, Index, load, tokens


def grams(text):
    return Counter(g for word in tokens(text) for g in
                   (('^'+word+'$')[i:i+3] for i in range(len(word))))


def cosine(a, b):
    norm = math.sqrt(sum(v*v for v in a.values()) * sum(v*v for v in b.values()))
    return sum(v*b.get(k, 0) for k, v in a.items()) / norm if norm else 0.0


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        with self.db:
            self.db.execute('CREATE TABLE IF NOT EXISTS chunks (source TEXT, paragraph INTEGER, text TEXT, hash TEXT, features TEXT, PRIMARY KEY(source,paragraph))')

    def close(self):
        self.db.close()

    def replace(self, folder):
        """Atomically replace the corpus, including removal of stale documents."""
        if not Path(folder).is_dir():
            raise ValueError('Corpus must be a directory')
        rows = [(c.source,c.paragraph,c.text,digest(c.text),json.dumps(grams(c.text),sort_keys=True)) for c in load(folder)]
        with self.db:
            self.db.execute('DELETE FROM chunks')
            self.db.executemany('INSERT INTO chunks VALUES (?,?,?,?,?)',rows)
        return len(rows)

    def search(self, question, k=3):
        if type(k) is not int or not 1 <= k <= 100:
            raise ValueError('k must be 1..100')
        q = set(tokens(question))
        if not q:
            return []
        rows = list(self.db.execute('SELECT * FROM chunks ORDER BY source,paragraph'))
        if not rows:
            return []
        chunks = [Chunk(s,p,t) for s,p,t,_,_ in rows]
        lexical = Index(chunks).search(question,k=len(chunks))
        query = grams(question)
        vectors = sorted([(cosine(query,json.loads(f)),s,p) for s,p,_,_,f in rows], key=lambda x:(-x[0],x[1],x[2]))
        fused = Counter()
        for ranking in ([(score,c.source,c.paragraph) for score,_,c in lexical],vectors):
            for rank,(score,s,p) in enumerate((x for x in ranking if x[0]>0),1):
                fused[s,p] += 1/(60+rank)
        data = {(s,p):(t,h,json.loads(f)) for s,p,t,h,f in rows}
        hits = []
        for (s,p),score in sorted(fused.items(),key=lambda x:(-x[1],x[0])):
            t,h,f = data[s,p]
            coverage = len(q.intersection(tokens(t)))/len(q)
            if coverage >= .5 or cosine(query,f) >= .55:
                hits.append({'source':s,'paragraph':p,'excerpt':t,'sha256':h,'score':round(score,8)})
        return hits[:k]

    def verify(self, citation):
        try:
            if type(citation['paragraph']) is not int or citation['paragraph'] < 1:
                return False
            row = self.db.execute('SELECT text,hash FROM chunks WHERE source=? AND paragraph=?',(citation['source'],citation['paragraph'])).fetchone()
            return bool(row and citation['excerpt']==row[0] and citation['sha256']==row[1]==digest(row[0]))
        except (KeyError,TypeError,sqlite3.InterfaceError,sqlite3.ProgrammingError):
            return False

    def answer(self, question, k=3):
        evidence = [c for c in self.search(question,k) if self.verify(c)]
        return {'status':'evidence_found' if evidence else 'insufficient_evidence',
                'answer':'\n\n'.join(c['excerpt'] for c in evidence), 'evidence':evidence}


def evaluate(store, cases, k=3):
    if not cases:
        raise ValueError('Empty evaluation dataset')
    recalls, abstentions, citations = [], [], []
    for case in cases:
        expected = {tuple(x) for x in case['expected']}
        result = store.answer(case['question'],k)
        hits = {(c['source'],c['paragraph']) for c in result['evidence']}
        if expected:
            recalls.append(len(expected & hits)/len(expected))
        else:
            abstentions.append(not hits)
        citations.extend(store.verify(c) for c in result['evidence'])
    mean = lambda xs: sum(xs)/len(xs) if xs else None
    return {'cases':len(cases),'k':k,'recall_at_k':mean(recalls),
            'unanswerable_abstention_rate':mean(abstentions),'citation_integrity':mean(citations)}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('database'); sub = p.add_subparsers(dest='command',required=True)
    sub.add_parser('index').add_argument('folder')
    sub.add_parser('ask').add_argument('question')
    sub.add_parser('evaluate').add_argument('cases')
    args = p.parse_args(); store = Store(args.database)
    try:
        if args.command == 'index': result = {'chunks':store.replace(args.folder)}
        elif args.command == 'ask': result = store.answer(args.question)
        else: result = evaluate(store,json.loads(Path(args.cases).read_text(encoding='utf-8')))
        print(json.dumps(result,indent=2))
    finally:
        store.close()
