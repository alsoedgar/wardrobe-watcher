"""Build weak silhouette labels on the CC0 training split only. No pretrained weights."""
import sys
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
import cv2 as cv
import numpy as np

cv.setNumThreads(1)
N = 160
y,x = np.mgrid[-1:1:160j,-1:1:160j]
r = np.maximum(abs(x),abs(y))

def segment(raw):
    im=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_COLOR)
    im=cv.resize(im,(N,N),interpolation=cv.INTER_AREA)
    init=np.where(r<.83,3,2).astype(np.uint8)
    init[(abs(x)+abs(y)>1.72)|(r>.99)]=0
    init[x*x+y*y<.017]=1
    cv.grabCut(im,init,None,None,None,2,cv.GC_INIT_WITH_MASK)
    m=(init%2).astype(np.uint8)
    m=cv.morphologyEx(m,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,labels,stats,_=cv.connectedComponentsWithStats(m)
    keep=stats[:,4]>180
    keep[0]=False
    m=keep[labels]
    if not .12<m.mean()<.73 or m[r>.94].mean()>.28 or m[r<.29].mean()<.53:return
    if np.linalg.norm(im[m].mean(0)-im[~m].mean(0))<40:return
    return np.dstack([im[:,:,::-1],255*m.astype(np.uint8)])

if __name__=="__main__":
    with ZipFile(sys.argv[1]) as archive, ThreadPoolExecutor(10) as pool:
        files=sorted(n for n in archive.namelist() if "/train/" in n and n.endswith(".jpg"))
        rows=[(name,result) for name,result in zip(files,pool.map(segment,map(archive.read,files))) if result is not None]
        print(len(rows),"training masks")
        np.savez(sys.argv[2],images=np.stack([i for _,i in rows]),files=[n for n,_ in rows])
