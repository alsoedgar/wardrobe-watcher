"""Random-initialized U-Net trained on weak labels and randomized composites."""
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def block(a, b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class Matte(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.ModuleList(block(a,b) for a,b in [(3,16),(16,32),(32,64),(64,96),(96,128)])
        self.up=nn.ModuleList(block(a+b,b) for a,b in [(128,96),(96,64),(64,32),(32,16)])
        self.out=nn.Conv2d(16,1,1)

    def forward(self,x):
        x=x/127.5-1
        skips=[]
        for stage in self.down:
            x=stage(x)
            skips.append(x)
            x=F.max_pool2d(x,2)
        x=skips.pop()
        for stage in self.up:
            x=stage(torch.cat([F.interpolate(x,scale_factor=2,mode="bilinear"),skips.pop()],1))
        return self.out(x)


def augment(batch):
    def rand(c=1,h=1):
        return torch.rand(len(batch),c,h,h,device=batch.device)
    rgb,mask=batch[:,:3].float()/255,batch[:,3:].float()/255
    # Change the surrounding color and illumination independently of the piece.
    background=rand(1)*.75+rand(3)*.25
    grain=F.interpolate(rand(1,12)-.5,size=160,mode="bilinear")*.10
    rgb=torch.where(rand()<.35,mask*rgb+(1-mask)*(background+grain),rgb)
    rgb=torch.lerp(rgb,rgb.mean(1,keepdim=True),rand().pow(3))
    rgb=(rgb-.5)*(.7+rand()*.65)+.35+.3*rand()+.12*(rand(3)-.5)
    a=(rand()-.5)*.40
    zoom=.86+rand()*.36
    c,s=a.cos()*zoom,a.sin()*zoom
    flip=(rand()-.5).sign()
    theta=torch.cat([c*flip,-s,(rand()-.5)*.23,s*flip,c,(rand()-.5)*.23],1).reshape(-1,2,3)
    grid=F.affine_grid(theta,batch.size(),align_corners=False)
    out=F.grid_sample(torch.cat([rgb,mask],1),grid,padding_mode="border",align_corners=False)
    return out[:,:3].clamp(0,1)*255,out[:,3:]


def train(path,epochs):
    torch.manual_seed(27)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    data=torch.tensor(np.load(path)["images"],device=dev).permute(0,3,1,2)
    net=Matte().to(dev,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.003,epochs=epochs,steps_per_epoch=(len(data)+39)//40)
    print(len(data),dev,sum(p.numel() for p in net.parameters()))
    for epoch in range(epochs):
        losses=[]
        for ids in torch.randperm(len(data),device=dev).split(40):
            x,y=augment(data[ids])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=="cuda" and torch.cuda.is_bf16_supported()):
                out=net(x.contiguous(memory_format=torch.channels_last)).float()
                p=out.sigmoid()
                dice=1-2*(p*y).sum()/(p.sum()+y.sum()+1e-6)
                loss=dice+F.binary_cross_entropy_with_logits(out,y)
            loss.backward()
            opt.step()
            schedule.step()
            losses.append(loss.detach())
        print(epoch+1,float(torch.stack(losses).mean()))
    torch.save(net.state_dict(),"cutout.pt")
    net=nn.Sequential(net.cpu().eval(),nn.Sigmoid()).eval()
    torch.onnx.export(net,torch.zeros(1,3,160,160),"cutout.onnx",input_names=["rgb"],
                      output_names=["alpha"],opset_version=17,dynamo=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("masks")
    parser.add_argument("--epochs",type=int,default=35)
    args=parser.parse_args()
    train(args.masks,args.epochs)
