"""Build local-only 64px retailer references and street queries. No user photos."""
from pathlib import Path
import sys,json,io,csv,zipfile,hashlib
import numpy as np,cv2,pyarrow.parquet as pq
from collect_amazon import category
from collections import defaultdict
from urllib.parse import urlsplit

def decode(data,box=None):
    img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_REDUCED_COLOR_2|cv2.IMREAD_IGNORE_ORIENTATION if box else cv2.IMREAD_COLOR)
    if img is None:return
    if box:
        x,y,w,h=box
        img=img[max(0,int(y/2)):int((y+h)/2),max(0,int(x/2)):int((x+w)/2)]
    if min(img.shape[:2])<12:return
    return cv2.resize(img,(64,64),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()

def write(file,items):
    meta=[];refs=[];queries=[];i=[];j=[];seen=set()
    for r,shop,street in items:
        valid=[]
        for im in shop:
            if im is None:continue
            key=hashlib.sha256(im).digest()
            if key not in seen:
                seen.add(key);valid.append(im)
        if not valid:continue
        refs.extend(valid);i.extend([len(meta)]*len(valid))
        for im in street:
            if im is not None:
                queries.append(im);j.append(len(meta))
        meta.append(r)
    print(file.name,len(meta),len(refs),len(queries),flush=True)
    if not meta:return
    np.savez(file,meta=json.dumps(meta),refs=np.stack(refs),queries=np.array(queries,dtype=np.uint8).reshape(-1,64,64,3),i=np.array(i,dtype=int),j=np.array(j,dtype=int))

def hm(root):
    types={'Trousers':'pants','Leggings/Tights':'pants','T-shirt':'t-shirt','Top':'t-shirt','Vest top':'t-shirt',
        'Dress':'dress','Sweater':'longsleeve','Cardigan':'longsleeve','Hoodie':'longsleeve','Jacket':'outwear','Blazer':'outwear','Coat':'outwear','Shorts':'shorts',
        'Blouse':'shirt','Polo shirt':'shirt','Shirt':'shirt','Skirt':'skirt','Jumpsuit/Playsuit':'dress',
        **{s:'hat' for s in ['Hat/beanie','Hat/brim','Cap/peaked']},
        **{s:'shoes' for s in ['Sneakers','Boots','Sandals','Other shoe','Ballerinas','Slippers','Pumps','Heeled sandals','Flat shoe']}}
    table=pq.read_table(root/'hm.parquet',columns=['article_id','prod_name','product_type_name','colour_group_name'])
    with zipfile.ZipFile(root/'hm.zip') as z:
        for r in table.to_pylist():
            code='%010d'%r['article_id'];typ=r['product_type_name']
            if typ not in types or code+'.jpg' not in z.NameToInfo:continue
            name='H&M '+r['prod_name']+' · '+r['colour_group_name']+' '+typ
            yield dict(name=name,brand="H&M",source="H&M",code=code,id=code,category=types[typ],domain="hm.com"),[decode(z.read(code+'.jpg'))],[]

def street(path):
    products=defaultdict(dict);photos=defaultdict(dict);tags={}
    labels={'pants':'pants','tops':'shirt','dresses':'dress','skirts':'skirt','footwear':'shoes','outerwear':'outwear','hats':'hat','shorts':'shorts'}
    for batch in pq.ParquetFile(path).iter_batches(12):
        for r in batch.to_pylist():
            cat=labels.get(r['category'])
            if not cat:continue
            k=str(r['product_id']);s=r['shop_photo_id'];q=r['street_photo_id']
            if s not in products[k]:products[k][s]=decode(r['shop_photo_image']['bytes'])
            if q not in photos[k]:
                box=[r[x] for x in ['left','top','width','height']]
                photos[k][q]=decode(r['street_photo_image']['bytes'],box)
            store='ModCloth' if urlsplit(r['shop_photo_url']).hostname=='modcloth-production-media.s3.amazonaws.com' else 'Street2Shop'
            tags[k]=dict(source=store,name=store+' · '+r['category'],code='',brand='',category=cat,id='S2S-'+k,domain='')
    for k,r in tags.items():
        yield r,list(products[k].values()),list(photos[k].values())

def misc(root):
    z=zipfile.ZipFile(root/'uniqlo.zip')
    rows=csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode('latin1')))
    bycode={r['Product ID'][1:7]:r for r in rows}
    for file in sorted((root/'uniqlo').glob('*.jpg')):
        code=file.name[:6];r=bycode[code]
        cat=category(r['Product Name']) or {'T-Shirts':'t-shirt','Bottoms':'pants','Shirts':'shirt','Outerwear':'outwear','Jumpers':'longsleeve','Dresses & Skirts':'dress'}.get(r['Category'])
        if not cat:continue
        yield dict(source='Uniqlo',name='Uniqlo '+r['Product Name'],code=r['Product ID'],brand='Uniqlo',id=r['Product ID'],category=cat,domain='uniqlo.com'),[decode(file.read_bytes())],[]
    for f in sorted((root/'am').glob('*.json')):
        r=json.loads(f.read_text())
        a,b=[decode((f.parent/(f.stem+'-'+i+'.jpg')).read_bytes()) for i in '01']
        if a is not None and b is not None and np.abs(a.astype(float)-b).mean()>5:yield r,[a],[b]

if __name__=='__main__':
    root=Path(sys.argv[1])
    if 'hm' in sys.argv:write(root/'hm.npz',hm(root))
    if 'street' in sys.argv:
        for p in sorted(root.glob('train*.parquet')):
            dest=p.with_suffix('.npz')
            if dest.exists():continue
            try:write(dest,street(p))
            except Exception as err:print(p.name,str(err)[:160])
    if 'misc' in sys.argv:write(root/'misc.npz',misc(root))
