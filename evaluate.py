import argparse, json
from pathlib import Path
from rag import ingest, build_index, retrieve

p = argparse.ArgumentParser()
p.add_argument('pdf_dir', type=Path)
p.add_argument('questions', type=Path)
p.add_argument('--k', type=int, default=4)
p.add_argument('--threshold', type=float, default=0.8)
a = p.parse_args()
index = build_index(ingest([(f.name, f.read_bytes()) for f in sorted(a.pdf_dir.glob('*.pdf'))]))
rows = json.loads(a.questions.read_text(encoding='utf-8'))
if not rows: raise ValueError('Provide at least one evaluation question')
scores = []
for row in rows:
    hits = retrieve(index, row['question'], a.k, a.threshold)
    rank = next((i for i,(d,_) in enumerate(hits,1) if d.metadata['source']==row['source'] and d.metadata['page']==row['page']), None)
    scores.append((int(rank is not None), 1/rank if rank else 0))
    print(row['question'], 'rank:', rank)
print(f'Hit rate@{a.k}: {sum(x[0] for x in scores)/len(scores):.3f}')
print(f'MRR@{a.k}: {sum(x[1] for x in scores)/len(scores):.3f}')
