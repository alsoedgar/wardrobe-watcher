"""Select garment review pairs by parent ASIN. No review text or user metadata exported."""
from pathlib import Path
import gzip,json,sys,re,threading,time,requests,io
from PIL import Image
import concurrent.futures as cf
def category(s):
    t=s.lower()
    for c,pattern in [
        ('shoes',r'shoe|boot|loafer|sneaker|sandal|heels|slipper'),
        ('outwear',r'jackets?|coats?|parka|blazer|outerwear|puffer'),
        ('dress',r'dress(es)?|gown|jumpsuit|romper'),('skirt',r'skirts?'),
        ('shorts',r'shorts|bermuda'),('pants',r'jeans|pants|trousers|leggings|joggers|chinos'),
        ('longsleeve',r'sweaters?|hoodie|sweatshirts?|cardigan|pullover|jumpers?|fleece|knitwear'),
        ('t-shirt',r't[ -]?shirts?|tees?|tank top|singlet|vest top|jersey'),
        ('shirt',r'shirts?|blouses?|tops?|polo|tunic|button.down'),('hat',r'hats?|beanie|caps?')]:
        if re.search(r'\b(?:'+pattern+r')',t):return c
    return ''
def records(path):
    try:
        with gzip.open(path) as f:
            for line in f:yield json.loads(line)
    except EOFError:pass
def collect(root):
    out=root/'am';out.mkdir(exist_ok=True)
    reviews={}
    for r in records(root/'rev.gz'):
        if r.get('verified_purchase') and r.get('images'):
            urls=[m.get('small_image_url') for m in r['images'] if m.get('small_image_url')]
            if urls:reviews[r['parent_asin']]=urls[0]
    candidates=[]
    for r in records(root/'meta.gz'):
        asin=r['parent_asin'];title=r.get('title','')
        if asin not in reviews or not r.get('images') or not category(title) or (out/(asin+'.json')).exists():continue
        if re.search('swim|underwear|lingerie|bikini|bra |panties|intimate|baby|kid[s ]|child',title,re.I):continue
        shop=r['images'][0].get('large','')
        if not shop:continue
        brand=r.get('store') or ''
        entry=dict(name=title[:160],category=category(title),brand=brand,id=asin,domain="amazon.com",code=str((r.get('details') or {}).get('Item model number',''))[:60],source='Amazon')
        candidates.append((entry,shop,reviews[asin]))
    print('candidates',len(candidates),flush=True)
    local=threading.local();stop=threading.Event()
    def save(t):
        if not hasattr(local,'client'):local.client=requests.Session()
        entry,shop,query=t
        try:
            imgs=[]
            for url in (shop,query):
                if stop.is_set() or not url.startswith('https://m.media-amazon.com/images/I/'):return
                time.sleep(.4)
                r=local.client.get(url,timeout=13)
                if r.status_code==429:stop.set();return
                if not r.ok:return
                im=Image.open(io.BytesIO(r.content)).convert('RGB')
                if min(im.size)<50:return
                im.thumbnail((160,160));imgs.append(im)
            for i,im in enumerate(imgs):im.save(out/(entry['id']+'-'+str(i)+'.jpg'),quality=92)
            (out/(entry['id']+'.json')).write_text(json.dumps(entry))
        except (requests.RequestException,OSError,ValueError):return
    with cf.ThreadPoolExecutor(4) as pool:list(pool.map(save,candidates))
    print('pairs',len(list(out.glob('*.json'))),flush=True)
if __name__=='__main__':collect(Path(sys.argv[1]))
