"""Evaluate the exported index with each test shoe query removed from its listing."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
from io import BytesIO

def run(folder):
    source=np.load(folder/"footwear.npz")
    db=np.load("catalog.npz")
    info=json.loads(str(db["meta"]))
    ids=source["ids"]
    raw=source["x"]
    vectors=db["vectors"].astype(np.float32)
    offset=len(info)-len(ids)
    first=len(vectors)-len(raw)
    session=ort.InferenceSession("similarity.onnx",providers=["CPUExecutionProvider"])
    probes=[];expected=[];excluded=[]
    for i,group in enumerate(ids):
        r=info[offset+i]
        family=r["brand"]+"|"+r["code"] if r["code"] else r["id"]
        if int(hashlib.sha256(family.encode()).hexdigest()[:8],16)%20:continue
        # Use the second angle as a JPEG query, never as a gallery image.
        buf=BytesIO()
        Image.fromarray(raw[group[1]]).save(buf,"JPEG",quality=90)
        rgb=np.asarray(Image.open(buf),np.float32).transpose(2,0,1)[None]
        probes.append(session.run(None,{"rgb":rgb})[0][0])
        expected.append(offset+i)
        excluded.append(first+group[1])
    scores=np.asarray(probes)@vectors.T
    scores[:,excluded]=-2
    owners=db["owner"]
    listing=np.full((len(scores),len(info)),-2.,np.float32)
    for row,similarities in zip(listing,scores):np.maximum.at(row,owners,similarities)
    main=scores[:,np.unique(owners,return_index=True)[1]]
    listing=np.where(listing>.95,listing,.9*main+.1*listing)
    top=np.argsort(-listing,axis=1)[:,:5]
    correct=top==np.asarray(expected)[:,None]
    pairs=[(info[i],info[j]) for i,j in zip(expected,top[:,0])]
    coded=[(a,b) for a,b in pairs if a["code"]]
    metrics=dict(queries=len(probes),pool=len(info),top1=float(correct[:,0].mean()),
        top5=float(correct.any(1).mean()),brand=sum(a["brand"]==b["brand"] for a,b in pairs)/len(pairs),
        coded_queries=len(coded),brand_and_code=sum((a["brand"],a["code"])==(b["brand"],b["code"]) for a,b in coded)/len(coded))
    file=Path("similarity.json")
    report=json.loads(file.read_text())
    report["multi_view_gallery_footwear"]=metrics
    file.write_text(json.dumps(report,indent=2))
    print(metrics)
if __name__=="__main__":run(Path(sys.argv[1]))
