"""Export retrieval network, multi-view index, catalog previews and held-out metrics."""
import sys,json,zipfile
from pathlib import Path
import numpy as np
import cv2,torch
from torch import nn
import torch.nn.functional as F
import onnxruntime as ort
from train_similarity import Matcher,load,evaluate,embed,augment

class Export(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
    def forward(self,rgb):
        return F.normalize(self.net(rgb)+self.net(rgb.flip(3)),dim=1)

@torch.no_grad()
def full_test(net,x,ids,meta,splits):
    # All reference products compete. Only the first view is enrolled for test products.
    results={}
    torch.manual_seed(842)
    gallery=embed(net,x[ids[:,0]])
    for label,shoe in [("altered_catalog_photo",False),("different_footwear_view",True)]:
        idx=torch.tensor(np.where(splits==0)[0],device="cuda")
        idx=idx[(ids[idx,0]!=ids[idx,1])==shoe]
        if not len(idx):continue
        probe=x[ids[idx,1]]
        if not shoe:probe=augment(probe)
        scores=embed(net,probe)@gallery.T
        top=scores.topk(5).indices
        hits=top==idx[:,None]
        def brand(i):return meta[int(i)]["brand"].lower()
        available=[(i,j) for i,j in zip(idx.tolist(),top[:,0].tolist()) if brand(i)]
        results[label]={"queries":len(idx),"pool":len(ids),"top1":hits[:,0].float().mean().item(),
          "top5":hits.any(1).float().mean().item(),"brand_queries":len(available),
          "same_brand_or_prefix":sum(brand(i)==brand(j) for i,j in available)/max(len(available),1)}
        coded=[(i,j) for i,j in available if meta[i]["code"]]
        if coded:
            results[label]["coded_queries"]=len(coded)
            results[label]["same_brand_and_code"]=sum(
                brand(i)==brand(j) and meta[i]["code"]==meta[j]["code"] for i,j in coded)/len(coded)
    return results

def export(root,mixed):
    torch.backends.cudnn.allow_tf32=False
    x,ids,meta,splits=load(root,mixed)
    net=Matcher().cuda()
    checkpoint="robust.pt" if "robust" in sys.argv else "mixed.pt" if mixed else "apparel.pt"
    net.load_state_dict(torch.load(root/checkpoint,weights_only=True))
    net.eval()
    metrics={"products":len(meta),"photos":len(x),"train_products":int((splits>=2).sum()),
        "validation_products":int((splits==1).sum()),"test_products":int((splits==0).sum()),
        "parameters":sum(t.numel() for t in net.parameters()),"full_gallery":full_test(net,x,ids,meta,splits)}
    print(metrics,flush=True)
    # Now enroll all views, after the evaluation.
    vectors=embed(net,x).cpu().numpy()
    owner=np.full(len(x),-1,dtype=np.int32)
    for i,indices in enumerate(ids.cpu().numpy()):owner[indices]=i
    assert (owner>=0).all()
    graph=Export(net.cpu()).eval()
    sample=x[:1].float().cpu()
    torch.onnx.export(graph,sample,"similarity.onnx",input_names=["rgb"],output_names=["vector"],opset_version=17,dynamo=False)
    session=ort.InferenceSession("similarity.onnx",providers=["CPUExecutionProvider"])
    assert np.allclose(session.run(None,{"rgb":sample.numpy()})[0],vectors[:1],atol=2e-5)
    torch.save(net.state_dict(),"similarity.pt")
    np.savez("catalog.npz",vectors=vectors.astype("float16"),owner=owner,meta=json.dumps(meta))
    with zipfile.ZipFile("catalog-thumbs.zip","w") as thumbs:
        for i,im in enumerate(x[ids[:,0]].permute(0,2,3,1).cpu().numpy()):
            thumbs.writestr(str(i),cv2.imencode(".jpg",im[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,89])[1].tobytes())
    Path("similarity.json").write_text(json.dumps(metrics,indent=2))

if __name__=="__main__":export(Path(sys.argv[1]),"mixed" in sys.argv)

