// Inverse texture mapping in body coordinates. Source pixels are always the
// trimmed cutout, never an illustration. Board copies can be discarded freely.
;(() => {
  const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x))
  function curve(points,t){
    for(let i=1;i<points.length;i++){
      const [a,x]=points[i-1],[b,y]=points[i]
      if(t<=b)return x+(y-x)*clamp((t-a)/(b-a))
    }
    return points.at(-1)[1]
  }
  // Reduce mid-scale folds in the illumination, without blurring the RGB
  // texture or borrowing background colors at the edges of the cutout.
  function press(source,strength){
    const {width:w,height:h,data}=source
    if(!strength)return source
    const stride=w+1
    const light=new Float64Array(stride*(h+1)),mass=new Float64Array(light.length)
    for(let y=0;y<h;y++){
      let sum=0,n=0
      for(let x=0;x<w;x++){
        const i=4*(y*w+x),k=(y+1)*stride+x+1,a=data[i+3]/255
        sum+=a*(data[i]*.299+data[i+1]*.587+data[i+2]*.114)
        n+=a
        light[k]=light[k-stride]+sum;mass[k]=mass[k-stride]+n
      }
    }
    function mean(x,y,r){
      const l=Math.max(x-r,0),u=stride*Math.max(y-r,0)
      const b=stride*Math.min(y+r+1,h),right=Math.min(w,x+r+1)
      return (light[b+right]-light[b+l]-light[u+right]+light[u+l])/
        Math.max(1,mass[b+right]-mass[b+l]-mass[u+right]+mass[u+l])
    }
    const out=data.slice(),radius=Math.max(4,Math.round(Math.min(w,h)*.048))
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const i=4*(y*w+x)
      if(data[i+3]<100)continue
      const local=mean(x,y,Math.max(1,radius>>3)),wide=mean(x,y,radius)
      const delta=wide-local
      const edge=Math.abs(data[i]*.299+data[i+1]*.587+data[i+2]*.114-local)
      const gain=1+strength*delta/((local+16)*(1+(delta/38)**4+(edge/19)**2))
      for(let j=0;j<3;j++)out[i+j]=data[i+j]*gain
    }
    return {width:w,height:h,data:out}
  }
  function drape(canvas,source,category,open,under,strength){
    const jacket=category==="outwear",tee=category==="t-shirt"
    const upper=jacket||tee||category==="shirt"||category==="longsleeve"
    const dress=category==="dress"
    const {width:w,height:h}=source
    if(w<30||h<30||(!upper&&!dress&&category!=="pants"&&category!=="shorts"&&category!=="skirt"))return
    const src=press(source,strength).data
    const width=upper?(jacket?330:304):dress?288:category==="skirt"?258:218
    const height={outwear:304,shirt:281,"t-shirt":270,longsleeve:282,dress:445,pants:400,shorts:193,skirt:246}[category]
    const W=2*width,H=2*height
    const ctx=canvas.getContext("2d"),out=ctx.createImageData(W,H)
    const rows=[]
    for(let y=0;y<h;y++){
      let l=0,r=w-1
      while(l<r&&src[4*(y*w+l)+3]<95)l++
      while(r>l&&src[4*(y*w+r)+3]<95)r--
      rows.push([l,r])
    }
    const row=t=>rows[Math.round(clamp(t)*(h-1))]
    const span=t=>{const [l,r]=row(t);return (r-l)/w}
    const long=upper&&!tee&&(jacket||category==="longsleeve"||span(.7)>.86*span(.29))
    const center=t=>{
      let sum=0
      for(let j=-3;j<=3;j++){const [l,r]=row(t+j*.009);sum+=(l+r)/2}
      return clamp(sum/7,w*.43,w*.57)
    }
    const mid=center(.5)
    // Recover sleeve-to-body boundaries from transparent underarm gaps.
    const sides=[-1,1].map(sign=>{
      const gaps=[]
      for(let i=39;i<84;i+=2){
        const y=Math.floor(h*i/100)
        for(let d=Math.floor(w*.18);d<w*.43;d++){
          const x=Math.round(mid+sign*d)
          if(src[4*(y*w+x)+3]<72){gaps.push(d);break}
        }
      }
      gaps.sort((a,b)=>a-b)
      return clamp(gaps[gaps.length>>1]||w*.317,w*.23,w*.38)
    })
    const sleeves=[0,1].map(side=>{
      let peak=0,stop=.925
      const track=rows.map(([l,r],y)=>{
        const outer=side?r:l,dir=side?-1:1
        let x=outer,best=0,pair=null
        while(Math.abs(x-outer)<w*.245&&x>=0&&x<w){
          if(src[4*(y*w+x)+3]<110){x+=dir;continue}
          const start=x
          while(x>=0&&x<w&&Math.abs(x-start)<w*.145&&src[4*(y*w+x)+3]>=110)x+=dir
          if(Math.abs(x-start)>best){best=Math.abs(x-start);pair=[x-dir,start]}
          if(best>w*.062)break
        }
        const reach=Math.abs(outer-mid)
        if(y>h*.32&&y<h*.87)peak=Math.max(peak,reach)
        if(y>h*.53&&reach<peak*.83)stop=Math.min(stop,y/h-.045)
        return best>w*.035?pair:null
      })
      for(let j=1;j<h;j++)track[j]??=track[j-1]
      for(let j=h-1;j>=0;j--)track[j]??=track[j+1]||[mid,mid]
      return {track,stop}
    })
    const torso=[[0,37],[.045,62],[.12,103],[.32,99],[.56,91],[.78,86],[1,95]]
    const skirt=[[0,84],[.21,98],[.42,103],[1,126]]
    const gown=[[0,45],[.09,95],[.23,93],[.39,75],[.55,96],[1,137]]
    const legs=[[0,84],[.16,100],[.32,102],[.63,92],[.93,91],[1,90]]
    const paint=(x,y,s,t,shade)=>{
      if(t<0||t>1||s<0||s>=w)return
      const i=(Math.round(t*(h-1))*w+Math.floor(s))*4,k=(y*W+x)*4
      if(src[i+3]<10)return
      for(let c=0;c<3;c++)out.data[k+c]=src[i+c]*shade
      out.data[k+3]=src[i+3]
    }
    for(let y=0;y<H;y++){
      const t=y/H,c=center(t),[left,right]=row(t)
      const wide=curve(upper?torso:dress?gown:category==="skirt"?skirt:legs,t)+(jacket?11:0)
      const gap=open?curve([[0,12],[.18,41],[.54,27],[.84,33],[1,45]],t):0
      const end=long?.96:.405
      const arm=curve([[.045,59],[.15,97],[.35,112],[.65,122],[1,129]],t)+(jacket?9:0)
      const radius=curve([[.04,0],[.13,22],[.26,27],[.5,23],[1,18]],t)+(jacket?3:0)
      for(let x=0;x<W;x++){
        const dx=(x-W/2)/2,side=dx<0?0:1,sign=side?1:-1,d=Math.abs(dx)
        const edge=side?right:left
        const body=long?sides[side]:Math.min(w*.39,Math.abs(edge-c))
        if(upper&&!under&&t>.04&&t<end&&Math.abs(d-arm)<radius){
          const u=(d-arm)/radius
          const {track,stop}=sleeves[side]
          const start=long?.237:.169
          const v=clamp(start+(t-.04)/(end-.04)*((long?stop:.315)-start)+u*.005)
          const [inside,outside]=track[Math.round(v*(h-1))]
          const sx=inside+(outside-inside)*(.5+.49*u)
          paint(x,y,sx,v,.98-.28*u*u+.041*Math.sin(56*t+4*u))
        }
        if(d>wide||d<gap)continue
        const f=(d-gap)/(wide-gap)
        // Retain necklines and curved hems, easing the texture over chest and hips.
        const v=t+.013*f*f-.009*Math.sin(Math.PI*t)
        const [a,b]=row(v)
        const boundary=side?b:a
        const extent=upper?Math.min(body,Math.abs(boundary-c)):Math.abs(boundary-c)
        let sx=c+sign*extent*(f*.94+.06*f*f*f)
        if(upper&&v>.22&&v<.967){
          const iy=Math.round(v*(h-1))
          while(Math.abs(sx-c)>w*.12&&src[(iy*w+Math.floor(sx))*4+3]<85)sx-=sign
        }
        const round=category==="pants"||category==="shorts"?Math.abs(2*f-1):f
        let light=1.045-.24*round**3+.024*Math.sin(f*23+3*t+sign)*f
        if(open)light*=.79+.21*clamp(f*7)
        if(under)light*=1-.27*clamp((d-18)/31)
        if(t>.955)light*=1-.12*(t-.955)/.045
        paint(x,y,sx,v,light)
      }
    }
    canvas.width=W;canvas.height=H;ctx.putImageData(out,0,0)
    return {w:width,h:height,x:0}
  }
  globalThis.Drape={drape,press}
})()
