"""Whole-verse safety check: cut one whole interior ayah out of a passing clip (it must not
be shown), and play one twice (it must be shown twice). A hold is safe.

  .venv/bin/python evaluation/verse_skip_repeat.py OUT.jsonl [BASE_RUN]
"""
import json,os,sys,tempfile,random
from pathlib import Path
sys.path[:0]=['scripts/v2','evaluation']
import numpy as np, engine as E, battery as B, present as P
V=P.verses(); SR=16000; base=B.load(sys.argv[2] if len(sys.argv)>2 else 'r51'); rng=random.Random(7); clips=[]
for s in('hist','pool','fresh','unseen','run_all'):
    for k,r in base[s].items():
        if r['status']!='pass' or r['duration']>120: continue
        W=r['words']; runs=[]
        for i,w in enumerate(W):
            if runs and runs[-1][0]==w[0]: runs[-1][2]=i
            else: runs.append([w[0],i,i])
        n=[q[0] for q in runs]
        ok=[j for j in range(1,len(runs)-1) if runs[j][0] in V and n.count(runs[j][0])==1 and [W[i][1] for i in range(runs[j][1],runs[j][2]+1)]==list(range(len(V[runs[j][0]]['words'])))]
        if ok: j=rng.choice(ok); clips.append((s,k,r,runs[j],runs[j+1][1]))
rng.shuffle(clips); clips=clips[:60]
out=open(sys.argv[1],'w')
from collections import Counter; C=Counter()
with tempfile.TemporaryDirectory() as tmp:
    for s,k,r,(key,a,b),nx in clips:
        y=B.decode(r['input']); W=r['words']; t0=int((W[a-1][3]+W[a][2])/2*SR); t1=int((W[b][3]+W[nx][2])/2*SR)
        for kind,x in(('skip',np.concatenate([y[:t0],y[t1:]])),('twice',np.concatenate([y[:t1],y[t0:]]))):
            p=Path(tmp)/'c.wav'; B.write_wav(p,x); res=E.run(p,None); ws=B.words_of(res); st=res['job']['status']
            n=len(V[key]['words']); said=sum(w[0]==key for w in ws)
            v='hold' if st!='pass' else ('RIGHT' if (said==0 if kind=='skip' else said==2*n) else 'WRONG')
            C[kind,v]+=1; out.write(json.dumps(dict(kind=kind,id=k,key=key,n=n,said=said,v=v,gaps=res['alignment'].get('gaps'),trusted=(res['alignment'].get('witness') or {}).get('trusted'),issues=res['quality']['issues']),ensure_ascii=False)+'\n'); out.flush()
print(len(clips),C)
