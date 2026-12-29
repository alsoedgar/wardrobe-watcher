"""Fine-tune the scratch network with JPEG perturbations and footwear-heavy batches."""
import sys,time
from pathlib import Path
import numpy as np
import cv2,torch
from torch.nn import functional as F
from train_similarity import Matcher,load,augment,embed

@torch.no_grad()
def validation(net,x,compressed,ids,splits):
    # Only training and validation references participate in model selection.
    ratios=[]
    for multi in (True,False):
        subset=ids[(ids[:,0]!=ids[:,1])==multi]
        chosen=ids[np.where(splits==1)[0]]
        chosen=chosen[(chosen[:,0]!=chosen[:,1])==multi]
        references=ids[np.where(splits==2)[0]] if not multi else ids[np.where(splits>1)[0]]
        references=references[(references[:,0]!=references[:,1])==multi]
        gallery=torch.cat([chosen,references])
        g=embed(net,x[gallery[:,0]])
        probe=compressed[chosen[:,1]]
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(411)
            q=embed(net,probe if multi else augment(probe))
        top=(q@g.T).topk(5).indices
        hit=top==torch.arange(len(q),device=x.device)[:,None]
        ratios.extend([hit[:,0].float().mean().item(),hit.any(1).float().mean().item()])
    return np.round(ratios,5)

def main(root):
    torch.manual_seed(991)
    x,ids,_,splits=load(root,True)
    compressed=[]
    for i,im in enumerate(x.permute(0,2,3,1).cpu().numpy()):
        jpeg=cv2.imencode(".jpg",im[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,75+i%22])[1]
        compressed.append(cv2.imdecode(jpeg,cv2.IMREAD_COLOR)[:,:,::-1])
    compressed=torch.tensor(np.stack(compressed),device="cuda").permute(0,3,1,2)
    net=Matcher().to("cuda",memory_format=torch.channels_last)
    net.load_state_dict(torch.load(root/"mixed.pt",weights_only=True))
    train=ids[np.where(splits>=2)[0]]
    shoes=train[train[:,0]!=train[:,1]]
    apparel=train[train[:,0]==train[:,1]]
    epochs=18;steps=90
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00028,weight_decay=.02,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(optimizer,.00032,epochs=epochs,steps_per_epoch=steps,pct_start=.13)
    true=torch.arange(256,device="cuda")
    best=-1
    for epoch in range(epochs+1):
        if epoch:
            net.train()
            for step in range(steps):
                group=torch.cat([p[torch.randperm(len(p),device="cuda")[:128]] for p in (shoes,apparel)])
                second=group[true,torch.randint(1,6,(256,),device="cuda")]
                views=torch.cat([group[:,0],second])
                images=torch.where(torch.rand((512,1,1,1),device="cuda")<.45,compressed[views],x[views])
                images=augment(images).contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    a,b=net(images).chunk(2)
                    logits=(a@b.T)*23
                    loss=(F.cross_entropy(logits,true)+F.cross_entropy(logits.T,true))*.5
                loss.backward();optimizer.step();sched.step()
        results=validation(net,x,compressed,ids,splits)
        print(epoch,results,flush=True)
        score=results@[1,.4,.7,.15]
        if score>best:
            best=score
            torch.save(net.state_dict(),root/"robust.pt")

if __name__=="__main__":main(Path(sys.argv[1]))
