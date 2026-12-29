"""Train a visual product retriever from random weights, with or without a second multi-view stage."""
import sys,json,math,copy,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from train import Residual

class Matcher(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[];c=3
        for width in [32,64,128,192]:
            layers.extend([nn.Conv2d(c,width,3,padding=1,bias=False),nn.MaxPool2d(2),
                           nn.BatchNorm2d(width),nn.SiLU(),Residual(width)])
            c=width
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),
            nn.Linear(192,192,bias=False),nn.BatchNorm1d(192))
    def forward(self,x):
        return F.normalize(self.net((x.float()-127.5)/64),dim=1)

def augment(x):
    b=len(x)
    def rnd(*s):return torch.rand((b,*s),device=x.device)
    angle=.34*(rnd()-.5);z=.78+rnd()*.39
    a=angle.cos()*z;v=angle.sin()*z;flip=torch.sign(rnd()-.5)
    transform=torch.stack([flip*a,-v,.21*(rnd()-.5),flip*v,a*(.83+.29*rnd()),.24*(rnd()-.5)],1)
    grid=F.affine_grid(transform.view(b,2,3),x.size(),align_corners=False)
    x=F.grid_sample(x.float(),grid,padding_mode="border",align_corners=False)
    x=x*(.79+.36*rnd(1,1,1))+28*(rnd(1,1,1)-.5)+18*(rnd(3,1,1)-.5)
    axis=torch.arange(64,device=x.device)/64
    mask=((axis-rnd(1)).abs()<.115)[:,:,None]&((axis-rnd(1)).abs()<.11)[:,None,:]
    return x.clamp_(0,255).masked_fill((mask&(rnd(1,1)<.25))[:,None],128)

def load(root,mixed):
    data=[];ids=[];products=[];splits=[]
    for name in ["apparel"]+(["footwear"] if mixed else []):
        d=np.load(root/(name+".npz"))
        meta=json.loads(str(d["meta"]))
        ids.append(d["ids"]+sum(map(len,data)))
        data.append(d["x"]);products.extend(meta)
        # Split before forming any positive pairs. Reserve whole footwear model families.
        import hashlib
        for item in meta:
            family=item["brand"]+"|"+item["code"] if item["code"] else item["id"]
            splits.append(int(hashlib.sha256(family.encode()).hexdigest()[:8],16)%20)
    x=torch.tensor(np.concatenate(data),device="cuda").permute(0,3,1,2)
    return x,torch.tensor(np.concatenate(ids),device="cuda"),products,np.array(splits)

@torch.no_grad()
def embed(net,x):
    net.eval()
    return torch.cat([F.normalize(net(t)+net(t.flip(3)),dim=1) for t in x.split(512)])

@torch.no_grad()
def evaluate(net,x,ids,indices):
    out={}
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(7313)
        for mode in ("altered","other_view"):
            sub=ids[indices]
            sub=sub[(sub[:,0]==sub[:,1]) if mode=="altered" else (sub[:,0]!=sub[:,1])]
            if len(sub)<2:continue
            refs=x[sub[:,0]]
            probe=augment(refs) if mode=="altered" else x[sub[:,1]]
            scores=embed(net,probe)@embed(net,refs).T
            top=scores.topk(min(5,len(refs)),dim=1).indices
            hits=top==torch.arange(len(refs),device=x.device)[:,None]
            out[mode]=dict(pool=len(refs),top1=round(hits[:,0].float().mean().item(),4),
                           top5=round(hits.any(1).float().mean().item(),4))
    return out

def run(root,epochs,mixed):
    torch.manual_seed(716)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision("high")
    x,ids,products,splits=load(root,mixed)
    train=torch.tensor(np.where(splits>=2)[0],device="cuda")
    brands=Counter(products[i]["brand"] for i in np.where(splits>=2)[0])
    brands={k:i for i,k in enumerate(k for k,n in brands.items() if n>=10 and k)}
    categories=sorted({p["category"] for p in products})
    target=torch.tensor([brands.get(p["brand"],-100) for p in products],device="cuda")
    cat=torch.tensor([categories.index(p["category"]) for p in products],device="cuda")
    net=Matcher().to("cuda",memory_format=torch.channels_last)
    if mixed:net.load_state_dict(torch.load(root/"apparel.pt",weights_only=True))
    heads=nn.ModuleList([nn.Linear(192,len(brands)),nn.Linear(192,len(categories))]).cuda()
    optimizer=torch.optim.AdamW(list(net.parameters())+list(heads.parameters()),lr=.002,weight_decay=.015,fused=True)
    b=256;steps=len(train)//b
    sched=torch.optim.lr_scheduler.OneCycleLR(optimizer,.0012 if mixed else .0025,epochs=epochs,steps_per_epoch=steps,pct_start=.12)
    true=torch.arange(b,device="cuda")
    best=-1;start=time.time()
    print("training",len(train),"products",len(x),"images",len(brands),"brand labels",flush=True)
    for epoch in range(epochs):
        net.train()
        loss_sum=0
        for batch in train[torch.randperm(len(train),device="cuda")][:steps*b].split(b):
            group=ids[batch]
            second=group[true,torch.randint(1,6,(b,),device="cuda")]
            images=augment(x[torch.cat([group[:,0],second])]).contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=net(images)
                u,v=z.chunk(2)
                scores=(u@v.T)*20
                loss=(F.cross_entropy(scores,true)+F.cross_entropy(scores.T,true))/2
                loss=loss+.14*F.cross_entropy(heads[0](z*14),target[batch].repeat(2))
                loss=loss+.22*F.cross_entropy(heads[1](z*14),cat[batch].repeat(2))
            loss.backward();optimizer.step();sched.step()
            loss_sum+=loss.detach()
        val=evaluate(net,x,ids,np.where(splits==1)[0])
        score=sum(r["top1"]+.2*r["top5"] for r in val.values())
        print(epoch+1,round(time.time()-start,1),round(loss_sum.item()/steps,3),val,flush=True)
        if score>best:
            best=score
            torch.save(net.state_dict(),root/("mixed.pt" if mixed else "apparel.pt"))

if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),"mixed" in sys.argv)
