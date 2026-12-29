"""Build training batches from Amazon Berkeley Objects and Fashion Product Images Small."""
from pathlib import Path
import sys,tarfile,gzip,json,csv,zipfile,io,re
import cv2
import numpy as np

def value(r,k):
    return (r.get(k) or [{}])[0].get("value","")

def footwear(root):
    products={}
    with tarfile.open(root/"listings.tar") as archive:
        for member in archive:
            if not member.name.endswith("json.gz"):continue
            for line in gzip.GzipFile(fileobj=archive.extractfile(member)):
                r=json.loads(line)
                if value(r,"product_type") not in ("SHOES","BOOT","SANDAL","TECHNICAL_SPORT_SHOE"):continue
                key=r.get("main_image_id")
                if not key or not value(r,"brand") or not r.get("other_image_id"):continue
                rank=(r.get("country")=="US",r.get("country") in ["GB","IN"],len(r["other_image_id"]))
                if key in products and products[key][0]>=rank:continue
                products[key]=(rank,dict(name=value(r,"item_name"),brand=value(r,"brand"),category="shoes",
                    code=value(r,"model_number") or value(r,"model_name"),id=r["item_id"],domain=r.get("domain_name","")),
                    [key]+r["other_image_id"][:5])
    with gzip.open(root/"images.csv.gz","rt") as f:
        paths={r["image_id"]:r["path"] for r in csv.DictReader(f)}
    wanted={paths[i] for _,_,imgs in products.values() for i in imgs if i in paths}
    raw={}
    with tarfile.open(root/"images.tar","r|",bufsize=1024*1024) as archive:
        for entry in archive:
            path=entry.name.removeprefix("images/small/")
            if path in wanted: raw[path]=archive.extractfile(entry).read()
    used=set()
    for _,meta,imgs in sorted(products.values(),key=lambda t:t[0],reverse=True):
        photos=[]
        for key in imgs:
            path=paths.get(key)
            if path in raw and path not in used:
                used.add(path)
                photos.append(raw[path])
        if len(photos)>1:yield meta,photos

def prepare(root,name,rows):
    catalog=[]; images=[]; indices=[]; seen=set()
    import hashlib
    for meta,files in rows:
        ids=[]
        for raw in files:
            im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if im is None:continue
            im=cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
            digest=hashlib.sha256(im).digest()
            if digest in seen:continue
            seen.add(digest)
            ids.append(len(images));images.append(im)
        if ids:
            catalog.append(meta)
            indices.append((ids+[ids[0]]*6)[:6])
    print(name,len(catalog),len(images),flush=True)
    np.savez(root/(name+".npz"),x=np.stack(images),ids=np.asarray(indices),meta=json.dumps(catalog))
def apparel(root):
    categories={
        "shirt":["Shirts","Tops","Tunics","Kurtas","Kurtis","Blouses"],
        "t-shirt":["Tshirts","Tank Tops","Tops & Tunics","Camisoles","Jerseys"],
        "longsleeve":["Sweatshirts","Sweaters","Shrug","Cardigans"],
        "outwear":["Jackets","Blazers","Coats","Rain Jacket","Waistcoat"],
        "pants":["Jeans","Trousers","Track Pants","Leggings","Jeggings","Churidar","Capris"],
        "shorts":["Shorts","Boxers"],"dress":["Dresses","Jumpsuit","Nightdress"],
        "skirt":["Skirts"],"hat":["Caps","Hat"],
        "shoes":["Sports Shoes","Casual Shoes","Formal Shoes","Heels","Flats","Sandals","Flip Flops"]
    }
    mapping={k:v for v,items in categories.items() for k in items}
    with zipfile.ZipFile(root/"styles.zip") as z:
        for line in z.read("styles.csv").decode("utf8","replace").splitlines()[1:]:
            cols=line.split(",",9)
            if len(cols)!=10 or cols[4] not in mapping:continue
            key=cols[0];title=cols[-1].strip('" ')
            if "images/"+key+".jpg" not in z.NameToInfo or not title:continue
            # Only use recurring title prefixes as weak supervision. They aren't verified brands.
            prefix=re.split(r"\s+(?:mens?|women'?s?|boys?|girls?|unisex|kids?)\b",title,flags=re.I)
            brand=prefix[0].strip() if len(prefix)>1 and len(prefix[0])<=30 else ""
            yield dict(name=title,brand=brand,category=mapping[cols[4]],code="",id=key,domain=""),[z.read("images/"+key+".jpg")]

if __name__=="__main__":
    root=Path(sys.argv[1])
    for key,fn in [("apparel",apparel),("footwear",footwear)]:
        if key in sys.argv[2:] or len(sys.argv)==2:prepare(root,key,fn(root))
