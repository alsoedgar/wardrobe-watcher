// Local image descriptors, measured only inside the garment mask.
;(() => {
  const palette=Object.entries(pieceColors).map(([name,hex])=>[name,hex.slice(1).match(/../g).map(ch=>parseInt(ch,16))])
  function analyze({width:w,height:h,data:a}){
    const counts={},profile=[],samples=[]
    let hx=0,hy=0,n=0
    for(let y=0;y<h;y++){
      let width=0
      for(let x=0;x<w;x++){
        const i=4*(y*w+x)
        if(a[i+3]<180)continue
        width++
        if(x<w*.21||x>w*.79||y<h*.15||y>h*.82)continue
        if(a[i+7]<180||a[i+w*4+3]<180)continue
        const diff=j=>Math.max(...[0,1,2].map(k=>Math.abs(a[i+k]-a[i+j+k])))
        hx+=diff(4)>23?1:0;hy+=diff(4*w)>23?1:0;n++
        if(n%4===0)samples.push([a[i],a[i+1],a[i+2]])
      }
      profile.push(width/w)
    }
    for(const rgb of samples){
      let best=Infinity,label
      for(const [name,c] of palette){
        const d=c.reduce((s,v,i)=>s+(rgb[i]-v)**2,0)+1.6*((rgb[2]-rgb[0])-(c[2]-c[0]))**2
        if(d<best){best=d;label=name}
      }
      counts[label]=(counts[label]||0)+1
    }
    const colors=Object.keys(counts).sort((a,b)=>counts[b]-counts[a])
    hx/=n||1;hy/=n||1
    const pattern=hx>.052&&hx>hy*2?"vertical stripe":hy>.052&&hy>hx*2?"horizontal stripe":
      Math.min(hx,hy)>.15?"plaid":Math.max(hx,hy)>.13?"patterned":""
    const band=t=>profile.slice(t,t+8).reduce((s,v)=>s+v,0)/8
    return {colors:colors.filter(k=>counts[k]>samples.length*.14).slice(0,3),pattern,
      shape:[band(15),band(32),band(52),band(75),band(86)],texture:[hx,hy]}
  }
  function label(f,category){
    if(!f)return ""
    const [shoulder,chest,waist,hip,hem]=f.shape
    if(category==="pants")return hem<chest*.56?"tapered":hem>chest*.95?"wide leg":"straight leg"
    if(category==="skirt"||category==="dress")return hem>waist*1.22?"flared":""
    if(category==="shirt"||category==="outwear")return hip>Math.max(chest,shoulder)*.86?"long sleeve":"short sleeve"
    return ""
  }
  function describe(f,category,color){
    const type=category==="outwear"?"jacket":category==="longsleeve"?"long sleeve top":category
    return [color,f?.pattern,label(f,category),type].filter(Boolean).join(" ")
  }
  function fromCanvas(canvas){
    const small=document.createElement("canvas")
    small.width=small.height=112
    const ctx=small.getContext("2d")
    ctx.drawImage(canvas,0,0,112,112)
    return analyze(ctx.getImageData(0,0,112,112))
  }
  async function fromPiece(piece){
    const c=document.createElement("canvas")
    await Cutout.paint(c,piece,piece.color)
    return fromCanvas(c)
  }
  function preview(c){
    const small=document.createElement("canvas")
    const ratio=Math.min(1,480/Math.max(c.width,c.height))
    small.width=Math.max(1,Math.round(c.width*ratio));small.height=Math.max(1,Math.round(c.height*ratio))
    const ctx=small.getContext("2d")
    ctx.fillStyle="#fff";ctx.fillRect(0,0,small.width,small.height)
    ctx.drawImage(c,0,0,small.width,small.height)
    return small.toDataURL("image/jpeg",.89)
  }
  async function scan(photo){
    const c=document.createElement("canvas")
    c.width=photo.width;c.height=photo.height
    const ctx=c.getContext("2d")
    await Cutout.automatic(photo.toDataURL("image/jpeg",.9),ctx)
    ctx.globalCompositeOperation="source-in";ctx.drawImage(photo,0,0)
    const box=Cutout.bounds(ctx.getImageData(0,0,c.width,c.height))
    if(!box)throw Error("No visible garment")
    const crop=document.createElement("canvas")
    crop.width=box[2];crop.height=box[3]
    crop.getContext("2d").drawImage(c,-box[0],-box[1])
    return {details:fromCanvas(crop),photo:preview(crop)}
  }
  function tag(text){
    const lines=text.split(/\r?\n/).map(s=>s.trim()).filter(Boolean)
    const style=text.match(/\b(?:style|model|sku|art|item)(?:\s+no)?[.:#\s-]*([a-z0-9][a-z0-9./-]{2,30})/i)?.[1]
    const size=text.match(/(?:\bsize[\s:.]*|^)([2-5]?X{0,3}[SL]|M|\d{1,3}(?:\s?[xX/]\s?\d{1,3})?)\s*$/im)?.[1]
    const name=lines.find(s=>s.length>2&&s.length<36&&!/\b(style|model|sku|art|item|size|made|wash|cotton|polyester|bleach|tumble|dry|iron|care|only|clean|machine|cold|warm|hang|line|flat|rn\s?\d*|ca\s?\d*)\b|%/i.test(s))
    return {brand:[name,style].filter(Boolean).join(" ").slice(0,64),size}
  }
  globalThis.Fabric={analyze,describe,fromPiece,scan,preview,tag}
})()
