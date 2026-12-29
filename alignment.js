// Layout in the same 356-unit frame as the illustrated garments.
// Only the board copy changes. Inventory photos keep their original geometry.
;(() => {
  const clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
  const median=(values,fallback)=>values.length?values.sort((a,b)=>a-b)[values.length>>1]:fallback
  function measure({width:w,height:h,data},category){
    const solid=(x,y)=>data[(y*w+x)*4+3]>=96
    function band(from,to,left=0,right=w){
      const centers=[],widths=[]
      for(let y=Math.floor(from*h);y<to*h;y++){
        let a=left,b=right-1
        while(a<=b&&!solid(a,y))a++
        while(b>=a&&!solid(b,y))b--
        if(b-a+1<(right-left)*.12)continue
        centers.push((a+b+1)/(2*w))
        widths.push((b-a+1)/w)
      }
      return {center:median(centers,(left+right)/(2*w)),width:median(widths,1)}
    }
    const bottom=["pants","shorts","skirt"].includes(category)
    const core=bottom?band(.05,.16):band(.44,.76)
    const center=clamp(core.center,.41,.59)
    const result={center,width:core.width}
    if(category==="pants"){
      const mid=Math.floor(w/2)
      result.cuffs=[band(.85,.96,0,mid).center,band(.85,.96,mid,w).center]
    }
    // Follow a gap between two upright shoes. Reject a continuous silhouette
    // or a gap visible only in a few rows (for instance a single boot).
    if(category==="shoes"&&w>=20&&h>=20&&w/h<1.55){
      const seam=[]
      let gaps=0
      for(let y=0;y<h;y++){
        const m=Math.floor(w/2)
        let best=m,dist=w
        for(let x=Math.ceil(w*.36);x<w*.64;x++){
          if(!solid(x,y)&&Math.abs(x-m)<dist){best=x;dist=Math.abs(x-m)}
        }
        const gap=dist<w && solid(Math.floor(.25*w),y)&&solid(Math.floor(.75*w),y)
        if(gap)gaps++
        seam.push(gap?best:null)
      }
      // Touching boots often have a notch at the heels and another at the toes.
      const notch=(start,end)=>seam.slice(start,end).filter(x=>x!==null).length
      if(gaps>h*.32 || (gaps>h*.12 && notch(0,h*.2)>h*.045 && notch(h*.8,h)>h*.045 && w/h<.95)){
        let last=-1
        for(let i=0;i<=h;i++){
          if(i<h&&seam[i]===null)continue
          const a=seam[last]??seam[i]??w/2,b=seam[i]??a
          for(let k=last+1;k<i;k++)seam[k]=a+(b-a)*(k-last)/(i-last)
          last=i
        }
        result.seam=seam
      }
    }
    return result
  }

  function layout(category,aspect,shape){
    const heights={pants:400,shorts:193,skirt:246,shirt:281,"t-shirt":270,
      longsleeve:282,outwear:304,dress:445,hat:85,shoes:116}
    const h=heights[category]
    let w=h*aspect
    if(["pants","shorts","skirt"].includes(category)){
      const waist=clamp(178/Math.max(.4,shape.width),190,category==="skirt"?290:220)
      w=clamp(w,waist*.95,waist*1.05)
    }else if(category==="hat")w=clamp(w,118,164)
    else if(category==="shoes")w=clamp(w,74,206)
    else if(category==="dress")w=clamp(w,197,319)
    else{
      const jacket=category==="outwear"
      const target=(jacket?231:198)/Math.max(.55,shape.width)
      w=clamp(.55*w+.45*target,jacket?265:206,jacket?342:316)
    }
    const x=clamp((.5-shape.center)*w,-(350-w)/2,(350-w)/2)
    return {w,h,x}
  }

  function arrange(board){
    const height=board.querySelector(".hat")?861:760
    const origin=height===861?115:15
    let ankles=[-59,59],shoeY=610
    function place(node,w,h,x,y){
      Object.assign(node.style,{left:(50+x/356*100)+"%",top:(origin+y)/height*100+"%",
        width:w/356*100+"%",height:h/height*100+"%"})
    }
    // Process trousers first, independent of the order pieces were added.
    for(const role of ["bottom","top","dress","layer","hat","shoes"]){
      const node=board.querySelector("."+role)
      const canvas=node?.querySelector("canvas.real")
      if(!canvas)continue
      const category=node.dataset.category
      const ctx=canvas.getContext("2d"),cw=canvas.width,ch=canvas.height
      const pixels=ctx.getImageData(0,0,cw,ch)
      const worn=board.classList.contains("worn")
      const shaped=worn&&Drape.drape(canvas,pixels,category,
        role==="layer"&&board.querySelector(".top,.dress")&&!board.classList.contains("closed"),
        role==="top"&&board.querySelector(".layer"),Number(board.dataset.press)/100)
      const shape=measure(shaped?ctx.getImageData(0,0,canvas.width,canvas.height):pixels,category)
      const {w,h,x}=shaped||layout(category,cw/ch,shape)
      const y={bottom:233,top:0,dress:0,layer:-9,hat:-105,shoes:shoeY}[role]
      if(shape.cuffs){
        const scale=node.dataset.scale/100
        const offset=x+w*node.dataset.x/100
        ankles=shape.cuffs.map(v=>clamp(offset+(v-.5)*w*scale,-129,129))
        shoeY=clamp(y+h*(.5+scale/2+node.dataset.y/100)-23,470,620)
      }
      if(shape.seam){
        // Clip each shoe along the measured gap, then space the pair at the cuffs.
        const distance=clamp(ankles[1]-ankles[0],86,245)
        const width=clamp(w/2,48,Math.min(81,distance-4))
        const total=distance+width
        const source=document.createElement("canvas")
        source.width=cw;source.height=ch
        source.getContext("2d").putImageData(pixels,0,0)
        canvas.width=Math.round(total*ch/h)
        for(const side of [0,1]){
          ctx.save()
          ctx.scale(canvas.width/total,1)
          ctx.translate(side?distance-width:0,0)
          ctx.scale(2*width/cw,1)
          ctx.beginPath()
          ctx.moveTo(side*cw,0)
          shape.seam.forEach((v,i)=>ctx.lineTo(v,i))
          ctx.lineTo(shape.seam.at(-1),ch)
          ctx.lineTo(side*cw,ch)
          ctx.clip()
          ctx.drawImage(source,0,0)
          ctx.restore()
        }
        place(node,total,h,(ankles[0]+ankles[1])/2,y)
      }else place(node,w,h,x,y)
    }
  }
  const api={measure,layout,arrange}
  if(typeof module!=="undefined")module.exports=api
  else window.GarmentAlignment=api
})()
