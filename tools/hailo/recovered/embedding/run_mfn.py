#!/usr/bin/env python3
"""Purpose-built model (arcface_mobilefacenet) on the SAME crops, model-agnostic alignment
(plain resize to 112, insightface norm). Isolates model capability from Frigate's landmark alignment.
Compare same/diff-person cos to Frigate's model (0.333/0.335)."""
import os, glob, itertools, numpy as np, onnxruntime as ort
try:
    import cv2
    def load(p): return cv2.cvtColor(cv2.imread(p),cv2.COLOR_BGR2RGB)
except Exception:
    from PIL import Image
    def load(p): return np.array(Image.open(p).convert("RGB"))
F=os.path.join(os.path.dirname(os.path.abspath(__file__)),"faces")
sess=ort.InferenceSession("arcface_mfn/mbf.onnx",providers=["CPUExecutionProvider"])
def emb(path):
    x=load(path)
    if x is None: return None
    x=cv2.resize(x,(112,112)).astype(np.float32) if 'cv2' in dir() else np.array(__import__('cv2').resize(x,(112,112)),np.float32)
    x=(x-127.5)/127.5
    blob=np.transpose(x,(2,0,1))[None].astype(np.float32)
    e=sess.run(None,{"data":blob})[0].reshape(-1)
    return e/(np.linalg.norm(e)+1e-9)
persons=[d for d in os.listdir(F) if d!="train" and os.path.isdir(os.path.join(F,d))]
data={}
for p in persons:
    ems=[(f,emb(f)) for f in sorted(glob.glob(os.path.join(F,p,"*.webp")))]
    data[p]=[(f,e) for f,e in ems if e is not None]
    print(p,len(data[p]))
def cos(a,b): return float(np.dot(a,b))
sp=[];dp=[]
for p,ems in data.items():
    for a,b in itertools.combinations([e for _,e in ems],2): sp.append(cos(a,b))
for (p,a),(q,b) in itertools.combinations([(p,e) for p,ems in data.items() for _,e in ems],2):
    if p!=q: dp.append(cos(a,b))
def dist(v):
    v=np.array(v); return dict(n=len(v),p50=round(float(np.percentile(v,50)),3),p90=round(float(np.percentile(v,90)),3),mean=round(float(v.mean()),3),max=round(float(v.max()),3)) if len(v) else {}
print("\n[mobilefacenet direct-resize] same-person:",dist(sp))
print("[mobilefacenet direct-resize] diff-person:",dist(dp))
print(f"separation={np.mean(sp)-np.mean(dp):.3f}")
# LOO with build_class_mean-equivalent (simple mean) + threshold sweep for FA/FR
from scipy import stats
def bcm(embs):
    arr=np.stack(embs,0)
    if len(arr)<5: return np.asarray(stats.trim_mean(arr,0.15,axis=0))
    keep=np.ones(len(arr),bool)
    for _ in range(3):
        mean=stats.trim_mean(arr[keep],0.15,axis=0); mn=mean/(np.linalg.norm(mean)+1e-9)
        en=arr/(np.linalg.norm(arr,axis=1,keepdims=True)+1e-9); c=en@mn
        nk=c>=0.30
        if nk.sum()<max(5,int(np.ceil(0.7*len(arr)))):
            top=np.argsort(-c)[:max(5,int(np.ceil(0.7*len(arr))))]; nk=np.zeros(len(arr),bool); nk[top]=True
        if np.array_equal(nk,keep): break
        keep=nk
    return np.asarray(stats.trim_mean(arr[keep],0.15,axis=0))
print("\nLOO held-out (arcface_mobilefacenet):")
POS=[];NEG=[]
for p,ems in data.items():
    if len(ems)<3: continue
    others={q:np.mean([e for _,e in data[q]],0) for q in data if q!=p}
    for k in range(len(ems)):
        mean=bcm([e for j,(_,e) in enumerate(ems) if j!=k]); q=ems[k][1]
        sc={q2:cos(q,m) for q2,m in others.items()}; sc[p]=cos(q,mean)
        best=max(sc,key=sc.get); (POS if best==p else NEG).append(sc[p])
print("POS(self-cos held-out):",dist(POS)); print("NEG:",dist(NEG))
for th in (0.3,0.4,0.5):
    fa=sum(1 for v in NEG if v>=th); tr=sum(1 for v in POS if v>=th); fr=len(POS)-tr
    print(f"thr raw-cos {th}: truepos={tr}/{len(POS)} falserej={fr} (negs above thr={fa})")
print("MFN DONE")
