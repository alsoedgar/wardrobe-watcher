"""Small sanity check against hand-traced polygons on six held-out CC0 photos."""
from zipfile import ZipFile
import json
import sys
from io import BytesIO
from PIL import Image, ImageDraw, ImageOps
import numpy as np
from demo import Wardrobe, ROOT

# Coordinates on 150 x 150 previews. Rough outlines, not pixel-perfect labels.
examples = [
    ("outwear",2,[[42,24,69,16,89,25,88,39,120,65,145,105,130,110,105,75,120,128,85,138,26,132,24,94,18,110,1,108,8,71,50,39]]),
    ("t-shirt",4,[[12,44,49,20,84,26,99,18,135,37,123,58,116,59,146,123,120,134,10,137,30,61]]),
    ("pants",0,[[30,118,39,72,59,25,74,28,98,23,113,56,128,131,93,142,80,75,64,145]]),
    ("shoes",4,[[36,36,43,17,61,14,76,28,74,75,63,120,45,129,29,124,24,88],
                [78,25,90,15,111,20,111,55,119,87,113,118,91,128,75,118,73,76]]),
    ("dress",3,[[54,17,89,26,118,20,111,40,139,124,116,129,25,127,18,116,33,72,52,40]]),
    ("shirt",2,[[4,118,17,58,36,46,80,22,114,39,138,91,135,135,114,132,112,94,108,130,65,134,22,121,26,90,18,122]])
]

if __name__ == "__main__":
    model = Wardrobe(json.loads((ROOT/"wardrobe.json").read_text()))
    scores=[]
    with ZipFile(sys.argv[1]) as archive:
        for category,index,polygons in examples:
            path=sorted(n for n in archive.namelist() if "/test/"+category+"/" in n and n.endswith(".jpg"))[index]
            image=ImageOps.exif_transpose(Image.open(BytesIO(archive.read(path)))).convert("RGB")
            pred=np.asarray(model.mask(image).resize((150,150)))>=128
            ref=Image.new("L",(150,150))
            for points in polygons:
                ImageDraw.Draw(ref).polygon(points,fill=255)
            truth=np.asarray(ref)>0
            scores.append((truth & pred).sum()/(truth | pred).sum())
            print(path,round(scores[-1],3))
    print("Mean IoU",round(np.mean(scores),3))
