"""Fetch small public reference photos for the product IDs in the Uniqlo research CSV."""
import concurrent.futures as cf,sys,pathlib,zipfile,io,csv,time,threading,random
import requests
from PIL import Image
root=pathlib.Path(sys.argv[1])
dest=root/'uniqlo'
dest.mkdir(exist_ok=True)
local=threading.local()
stop=threading.Event()
def fetch(row):
    if stop.is_set():return
    code=row["Product ID"][1:7]
    if not code.isdecimal():return
    if not hasattr(local,'client'):local.client=requests.Session()
    for color in ['09','00','69']:
        if stop.is_set():return
        file=dest/(code+'-'+color+'.jpg')
        if file.exists():return
        url=f'https://image.uniqlo.com/UQ/ST3/WesternCommon/imagesgoods/{code}/item/goods_{color}_{code}.jpg?width=250'
        try:
            time.sleep(.5)
            r=local.client.get(url,timeout=15)
            if r.status_code in (403,429):
                print('paused',r.status_code,flush=True);stop.set();return
            if r.status_code!=200:continue
            im=Image.open(io.BytesIO(r.content))
            if im.width<100:continue
            im.verify()
            file.write_bytes(r.content)
            return
        except (requests.RequestException,OSError):return
z=zipfile.ZipFile(root/'uniqlo.zip')
rows=csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode('latin1')))
items=list({r['Product ID']:r for r in rows if r['Category'] in ('T-Shirts','Bottoms','Shirts','Outerwear','Jumpers','Dresses & Skirts')}.values())
random.Random(999).shuffle(items)
print(len(items),flush=True)
with cf.ThreadPoolExecutor(4) as t:list(t.map(fetch,items))
print(len(list(dest.glob('*.jpg'))),flush=True)
