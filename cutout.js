// Keep the full uncropped alpha channel for subsequent brush edits.
;(() => {
  const image = async src => {
    const img=new Image()
    img.src=src
    await img.decode()
    return img
  }
  const bounds = ({data,width,height}) => {
    let left=width,right=-1,top=height,bottom=-1
    for(let i=3;i<data.length;i+=4){
      if(data[i]<64)continue
      const x=(i>>2)%width,y=Math.floor((i>>2)/width)
      left=Math.min(left,x);right=Math.max(right,x)
      top=Math.min(top,y);bottom=Math.max(bottom,y)
    }
    return right<0?null:[left,top,right-left+1,bottom-top+1]
  }
  async function automatic(photo,ctx){
    const jpeg=Uint8Array.from(atob(photo.split(",")[1]),ch=>ch.charCodeAt(0))
    const response=await fetch("/mask",{method:"POST",body:jpeg,headers:{"Content-Type":"image/jpeg"},signal:AbortSignal.timeout(12000)})
    if(!response.ok)throw Error("Mask failed")
    const mask=await createImageBitmap(await response.blob())
    const {width:w,height:h}=ctx.canvas
    ctx.drawImage(mask,0,0,w,h)
    mask.close()
    const alpha=ctx.getImageData(0,0,w,h)
    for(let i=0;i<alpha.data.length;i+=4)alpha.data[i+3]=alpha.data[i]
    ctx.putImageData(alpha,0,0)
  }

  async function edit(host,item,save){
    save.disabled=true
    host.innerHTML='<canvas aria-label="Garment cutout"></canvas><small role="status">Removing the background locally…</small>'+
      '<div class="brush" hidden><button type="button">Erase</button><button type="button">Restore</button>'+
      '<button type="button">Undo</button><button type="button">Reset</button></div>'+
      '<label class="strokeWidth">Brush size <input type="range" min="3" max="46" value="14"></label>'
    const canvas=host.querySelector("canvas"),ctx=canvas.getContext("2d",{willReadFrequently:true})
    const status=host.querySelector("small"), controls=host.querySelector(".brush")
    const [erase,restore,undo,reset]=controls.querySelectorAll("button")
    let source
    try{source=await image(item.photo)}catch{status.textContent="Photo unavailable.";save.disabled=false;return}
    canvas.width=source.width;canvas.height=source.height
    const w=canvas.width,h=canvas.height
    let fallback=false
    try{
      if(item.cutout)ctx.drawImage(await image(item.cutout),0,0,w,h)
      else await automatic(item.photo,ctx)
    }catch{fallback=true;ctx.drawImage(source,0,0)}
    const tint=()=>{
      ctx.globalCompositeOperation="source-in"
      ctx.drawImage(source,0,0)
      ctx.globalCompositeOperation="source-over"
    }
    tint()
    const snap=()=>ctx.getImageData(0,0,w,h)
    const initial=snap(), history=[]
    function check(){
      const ok=!!bounds(snap())
      status.textContent=!ok?"Restore part of the garment to save.":fallback?"Automatic removal unavailable. Erase the background manually.":"Drag on the photo to touch up the edges."
      save.disabled=!ok
      undo.disabled=!history.length
    }
    function remember(){history.push(snap());if(history.length>8)history.shift()}
    let tool="erase",last
    function select(mode){
      tool=mode
      erase.setAttribute("aria-pressed",String(mode==="erase"))
      restore.setAttribute("aria-pressed",String(mode==="restore"))
    }
    erase.onclick=()=>select("erase")
    restore.onclick=()=>select("restore")
    undo.onclick=()=>{if(history.length)ctx.putImageData(history.pop(),0,0);check()}
    reset.onclick=()=>{remember();ctx.putImageData(initial,0,0);check()}
    function stroke(event){
      const rect=canvas.getBoundingClientRect()
      const x=(event.clientX-rect.left)*w/rect.width, y=(event.clientY-rect.top)*h/rect.height
      ctx.globalCompositeOperation=tool==="erase"?"destination-out":"source-over"
      ctx.lineWidth=host.querySelector("input").valueAsNumber*w/rect.width;ctx.lineCap="round"
      ctx.beginPath();ctx.moveTo(...(last||[x+.01,y]));ctx.lineTo(x,y);ctx.stroke()
      ctx.globalCompositeOperation="source-over"
      if(tool==="restore")tint()
      last=[x,y]
    }
    canvas.onpointerdown=e=>{
      if(!e.isPrimary)return
      remember();canvas.setPointerCapture(e.pointerId);stroke(e)
    }
    canvas.onpointermove=e=>{if(last&&canvas.hasPointerCapture(e.pointerId))stroke(e)}
    canvas.onlostpointercapture=()=>{last=null;check()}
    controls.hidden=false
    select("erase");check()
    return ()=>save.disabled?null:canvas.toDataURL("image/png")
  }

  // Render at the visible garment bounds. Only tint copies for a color preview.
  async function paint(canvas,piece,color){
    const src=await image(piece.cutout)
    canvas.width=src.width;canvas.height=src.height
    const ctx=canvas.getContext("2d",{willReadFrequently:true})
    ctx.drawImage(src,0,0)
    const pixels=ctx.getImageData(0,0,src.width,src.height),box=bounds(pixels)
    if(!box)return
    if(color!==piece.color){
      const rgb=pieceColors[color].slice(1).match(/../g).map(v=>parseInt(v,16))
      const a=pixels.data
      let total=0,n=0
      const lum=i=>.3*a[i]+.59*a[i+1]+.11*a[i+2]
      for(let i=0;i<a.length;i+=4)if(a[i+3]>63){total+=lum(i);n++}
      if(n>0){
        const avg=total/n
        for(let i=0;i<a.length;i+=4){
          if(a[i+3]===0)continue
          const delta=lum(i)-avg
          for(let k=0;k<3;k++)a[i+k]=rgb[k]+delta*.85
        }
      }
    }
    canvas.width=box[2];canvas.height=box[3]
    ctx.putImageData(pixels,-box[0],-box[1])
  }
  window.Cutout={edit,paint,automatic,bounds}
})()
