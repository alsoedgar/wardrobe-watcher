;(() => {
  "use strict"
  const root = el("closet"), dialog = el("popup")
  const { slot, looks, similar, evaluateLook } = ClosetEngine
  const esc = text => String(text).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;")
  const pretty = text => text[0].toUpperCase()+text.slice(1)
  const option = (value,text,selected) => '<option value="'+esc(value)+'" '+(selected?"selected":"")+'>'+esc(text)+'</option>'
  const btn = (id,text,css="bare") => '<button type="button" class="'+css+'" id="'+id+'">'+text+'</button>'
  const click = (id,fn) => {if(el(id))el(id).onclick=fn}
  const uid = () => crypto.randomUUID()
  const sample = [
    ["Olive jacket","outwear","olive"],["White tee","t-shirt","white"],["Blue jeans","pants","blue"],
    ["Cream sneakers","shoes","cream"],["Oxford shirt","shirt","light blue"],["Tan chinos","pants","tan"],
    ["Navy sweater","longsleeve","navy"],["Black skirt","skirt","black"],["Canvas cap","hat","cream"],
    ["Wine jacket","outwear","burgundy"],["Linen shirt","shirt","cream"],["Black sneakers","shoes","black"]
  ].map(([name,category,color],i)=>({id:"ex"+i,name,category,color,owned:i<9}))
  const modes = {current:{items:[],looks:[]},example:{items:sample,looks:[]}}
  let mode="current", owned=true, filter="", ids=[], anchor, variants={}, position=0, wish=false
  let season="all", occasion="all", includeLayer=true, includeHat=false, lockedIds=[]
  const data = () => modes[mode]
  const get = id => data().items.find(p=>p.id===id)
  const view = p => variants[p.id] || p.color
  let worn=true,closed=false,press=55
  const display = (p,shade=view(p)) => p.cutout ?
    '<canvas class="real" data-id="'+p.id+'" data-color-name="'+shade+'" role="img" aria-label="'+esc(p.name)+'"></canvas>' : drawPiece(p.category,shade)
  function paintPhotos(container){
    const paint=c=>{
      const p=get(c.dataset.id)
      if(p)return Cutout.paint(c,p,c.dataset.colorName).catch(()=>{c.outerHTML=drawPiece(p.category,c.dataset.colorName)})
    }
    container.querySelectorAll(".silhouette").forEach(board=>{
      Promise.all(Array.from(board.querySelectorAll("canvas.real"),paint)).then(()=>{
        if(board.isConnected)GarmentAlignment.arrange(board)
      })
    })
    container.querySelectorAll("canvas.real:not(.silhouette canvas)").forEach(paint)
  }
  const editorIcon='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m4 16 12-12a2.8 2.8 0 0 1 4 4L8 20l-5 1ZM14 6l4 4"/></svg>'
  const positions={hat:-105,top:0,dress:0,layer:-9,bottom:233,shoes:610}
  const dims={outwear:[336,306],shirt:[304,286],"t-shirt":[304,274],longsleeve:[310,282],dress:[288,445],
    pants:[222,400],shorts:[230,200],skirt:[262,250],shoes:[200,115],hat:[160,88]}

  function setMode(key){
    mode=key
    owned=data().items.some(p=>p.owned)||!data().items.length
    filter="";position=0;wish=false;variants={};lockedIds=[]
    const first=data().items.find(p=>p.owned===owned)
    anchor=first?.id
    ids=first ? (looks(data().items,anchor)[0]?.ids || [anchor]) : []
    if(key==="example" && ["ex0","ex1","ex2","ex3"].every(id=>get(id)?.owned)){
      ids=["ex0","ex1","ex2","ex3"];anchor="ex0"
    }
    draw()
  }
  const ready = Promise.all(["current","example"].map(async key=>{
    const saved=await ClosetStore.read(key)
    if(saved)modes[key]=saved
  })).then(()=>{
    if(typeof ClosetStore.onExternalChange==="function"){
      ClosetStore.onExternalChange(async changedKey=>{
        if(changedKey!==mode)return
        const latest=await ClosetStore.read(changedKey).catch(()=>null)
        if(latest){modes[changedKey]=latest;draw("Updated from another tab.")}
      })
    }
    setMode("current")
  }).catch(()=>{
    root.textContent="This browser blocked local storage. Allow site data to use the closet."
  })

  async function persist(next,key=mode){
    try{
      await ClosetStore.write(next,key)
      modes[key]=next
      return true
    }catch(e){window.alert("Could not save changes. "+e.message);return false}
  }
  function put(id){
    const item=get(id), where=slot(item.category)
    ids=ids.filter(old=>{
      const s=slot(get(old)?.category)
      return s && s!==where && !(where==="dress" && ["top","bottom"].includes(s))
        && !(s==="dress" && ["top","bottom"].includes(where))
    })
    ids.push(id);anchor=id;position=0
    lockedIds=lockedIds.filter(k=>ids.includes(k))
    variants=Object.fromEntries(Object.entries(variants).filter(([k])=>ids.includes(k)))
  }
  function remove(){
    ids=ids.filter(id=>id!==anchor)
    lockedIds=lockedIds.filter(id=>id!==anchor)
    delete variants[anchor]
    anchor=ids.at(-1);position=0;draw()
  }
  function selectPiece(id){
    if(id===anchor && ids.includes(id)){document.querySelector(".board").scrollIntoView({block:"nearest"});return}
    put(id);draw()
  }
  function figure(selected=ids.map(get).filter(Boolean)){
    const hat=selected.some(x=>x.category==="hat")
    const height=hat?861:760
    const markup=selected.map(p=>{
      const place=slot(p.category)
      const [w,h]=dims[p.category]
      const offset=(hat?115:15)+positions[place]
      const {scale,x,y}=p.placement || {scale:100,x:0,y:0}
      return '<span class="'+place+'" data-category="'+p.category+'" data-scale="'+scale+'" data-x="'+x+'" data-y="'+y+'" style="transform:translate('+(-50+x)+'%,'+y+'%) scale('+scale/100+');top:'+offset/height*100+'%;width:'+w/356*100+'%;height:'+h/height*100+'%">'+display(p)+'</span>'
    }).join("")
    return '<div class="silhouette '+(worn?"worn":"")+(closed?" closed":"")+'" data-press="'+press+'" aria-label="'+esc(selected.map(p=>p.name+" in "+view(p)).join(", "))+'" role="img">'+markup+'</div>'
  }

  function draw(message=""){
    const {items,looks:saved}=data(), item=get(anchor), isDemo=mode==="example"
    const subset=items.filter(p=>p.owned===owned && (!filter || slot(p.category)===filter))
    const tabs=[["","All types"],["top","Tops"],["bottom","Bottoms"],["layer","Outerwear"],["dress","Dresses"],["shoes","Shoes"],["hat","Hats"]]
    const tiles=subset.map(p=>'<button class="tile" data-piece="'+p.id+'" aria-pressed="'+ids.includes(p.id)+'"><span class="garment">'+
      (p.photo&&!p.cutout?'<img alt="" src="'+p.photo+'">':display(p,p.color))+'</span><span>'+esc(p.name)+'</span></button>').join("")
    const swatches=item?[...new Set([item.color,view(item),"tan","navy","black","olive","cream","burgundy"])].slice(0,5).map(c=>
      '<button class="swatch" aria-pressed="'+(view(item)===c)+'" aria-label="Preview '+c+'" title="'+pretty(c)+'" data-swatch="'+c+'"><span style="background:'+pieceColors[c]+'"></span></button>').join(""):""
    const shopping=ids.map(get).filter(p=>!p.owned)
    const variant=ids.some(id=>variants[id] && variants[id]!==get(id).color)
    const boardPieces=ids.map(get).filter(Boolean).map(p=>({...p,color:view(p)}))
    const report=typeof evaluateLook==="function"&&boardPieces.length>=2?evaluateLook(boardPieces):null
    const verdictSlug=report?report.verdict.toLowerCase().replace(/\s+/g,"-"):""
    const verdictCard=report?'<div class="harmony harmony-'+verdictSlug+'" aria-live="polite"><div class="harmony-head"><strong>'+esc(report.verdict)+'</strong><span>'+report.score+'/100</span></div>'+
      (report.warnings.length?'<ul class="harmony-warn">'+report.warnings.map(w=>'<li>'+esc(w)+'</li>').join("")+'</ul>':"")+
      (report.reasons.length?'<p class="harmony-ok">'+esc(report.reasons.slice(0,2).join(" "))+'</p>':"")+'</div>':""
    const isLocked=item&&lockedIds.includes(item.id)
    root.innerHTML='<div class="columns"><div class="list"><div class="bar"><h1>'+(isDemo?"Example closet":"My closet")+'</h1><div class="bar">'+btn("switch",isDemo?"Open my closet":"Try example closet","bare alt")+btn("newItem","+ Add piece","")+'</div></div>'+
      '<div class="tabs"><button class="bare" id="ownTab" aria-pressed="'+owned+'">Owned '+items.filter(p=>p.owned).length+'</button>'+
      '<button id="wishTab" class="bare" aria-pressed="'+(!owned)+'">Wish list '+items.filter(p=>!p.owned).length+'</button>'+
      '<select id="typeFilter" aria-label="Filter by type">'+tabs.map(([id,name])=>option(id,name,id===filter)).join("")+'</select></div>'+
      (tiles?'<div class="rack">'+tiles+'</div>':'<div class="empty">'+(filter?"No pieces match this filter.":owned?"Add your first piece by hand or use Identify.":"Save something you might buy here.")+'</div>')+
      '<div class="foot bar"><span>'+(isDemo?"These example pieces are separate from your closet.":"Stored in this browser")+'</span>'+
      (!isDemo?btn("export","Back up")+btn("import","Restore")+'<input id="restore" type="file" accept=".json" hidden>':"")+'</div></div>'+
      '<section class="board"><div class="bar"><h1>Outfit board</h1>'+btn("saved","Saved ("+saved.length+")")+'</div>'+
      (ids.some(id=>get(id)?.cutout)?'<div class="pose">'+btn("pose",worn?"Show flat lay":"Show worn view")+
        (worn&&ids.some(id=>get(id)?.category==="outwear"&&get(id).cutout)&&ids.some(id=>["top","dress"].includes(slot(get(id)?.category)))?btn("zip",closed?"Open jacket":"Close jacket"):"")+'</div>':"")+
      (worn&&ids.some(id=>get(id)?.cutout&&!["shoes","hat"].includes(get(id)?.category))?'<label class="smoothing">Smooth wrinkles <input type="range" id="press" min="0" max="100" step="5" value="'+press+'"><span>'+press+'%</span></label>':"")+
      '<div class="stage">'+(item?figure()+
       '<div class="choice"><strong>'+esc(item.name)+'</strong><button class="bare" id="edit" aria-label="Edit piece">'+editorIcon+'</button></div>'+
       '<div class="swatches">'+swatches+btn("allColors","More","bare alt")+'</div>'+
       '<div class="actions">'+btn("style",position?"Next idea":"Style this piece","")+btn("saveLook","Save look","")+'</div>'+verdictCard:
       '<div class="empty">Choose a piece to start an outfit.</div>')+
      '<p class="note" id="message" role="status">'+esc(message)+'</p></div>'+
      (item?'<div class="tools bar">'+(item.cutout?btn("adjust","Adjust fit"):"")+btn("lock",isLocked?"Unlock piece":"Lock piece")+btn("similar","Find similar")+btn("remove","Take off")+btn("shop","Shop piece")+'</div>'+
       '<div class="style-opts"><label>Season <select id="seasonFilter">'+[["all","Any"],["warm","Warm"],["cool","Cool"]].map(([v,t])=>option(v,t,v===season)).join("")+'</select></label>'+
       '<label>Occasion <select id="occasionFilter">'+[["all","Any"],["casual","Casual"],["smart","Smart"],["formal","Formal"]].map(([v,t])=>option(v,t,v===occasion)).join("")+'</select></label>'+
       '<label><input id="includeLayer" type="checkbox" '+(includeLayer?"checked":"")+'> Layer</label>'+
       '<label><input id="includeHat" type="checkbox" '+(includeHat?"checked":"")+'> Hat</label>'+
       '<label><input id="includeWish" type="checkbox" '+(wish?"checked":"")+'> +1 wish</label></div>':"")+
      (shopping.length?'<p class="info">Wish list · '+esc(shopping.map(p=>p.name).join(", "))+'</p>':"")+
      '<p class="info">'+(variant?"Color preview · Owned pieces stay unchanged.":item?.photo&&!item.cutout?"Edit this piece to remove its background.":"Outfit preview · Size and fit may vary.")+'</p></section></div>'
    paintPhotos(root)
    click("pose",()=>{worn=!worn;draw()})
    if(el("press")){
      const input=el("press")
      let timer
      input.oninput=()=>{
        press=input.valueAsNumber
        input.nextElementSibling.textContent=press+"%"
        clearTimeout(timer)
        timer=setTimeout(()=>{
          if(!input.isConnected)return
          const stage=root.querySelector(".stage")
          stage.querySelector(".silhouette").outerHTML=figure()
          paintPhotos(stage)
        },90)
      }
    }
    click("zip",()=>{closed=!closed;draw()})
    const tab = value=>{owned=value;filter="";draw()}
    click("ownTab",()=>tab(true));click("wishTab",()=>tab(false))
    el("typeFilter").onchange=e=>{filter=e.target.value;draw()}
    root.querySelectorAll("[data-piece]").forEach(b=>b.onclick=()=>selectPiece(b.dataset.piece))
    root.querySelectorAll("[data-swatch]").forEach(b=>b.onclick=()=>{
      variants[anchor]=b.dataset.swatch;position=0;draw("Preview in "+view(item))
    })
    if(item){
      el("includeWish").onchange=e=>{wish=e.target.checked;position=0;draw(wish?"Style this piece can use one wish list item.":"Style this piece uses owned additions.")}
      el("includeLayer").onchange=e=>{includeLayer=e.target.checked;position=0;draw()}
      el("includeHat").onchange=e=>{includeHat=e.target.checked;position=0;draw()}
      el("seasonFilter").onchange=e=>{season=e.target.value;position=0;draw()}
      el("occasionFilter").onchange=e=>{occasion=e.target.value;position=0;draw()}
      click("lock",()=>{
        lockedIds=lockedIds.includes(item.id)?lockedIds.filter(k=>k!==item.id):[...lockedIds,item.id]
        position=0;draw(lockedIds.includes(item.id)?"Locked "+item.name+" in outfit ideas.":"Unlocked "+item.name+".")
      })
    }
    click("newItem",()=>edit({owned,category:"t-shirt",name:"",color:"white"},"current"))
    click("edit",()=>edit(item,mode))
    click("adjust",()=>{
      const placement={scale:100,x:0,y:0,...item.placement}
      show("Align piece",'<div class="ideas"><div id="fitView"></div><div class="placement">'+
        [["scale","Size",60,150],["x","Across",-40,40],["y","Height",-40,40]].map(([k,label,min,max])=>
          '<label>'+label+'<input type="range" name="'+k+'" value="'+placement[k]+'" min="'+min+'" max="'+max+'"></label>').join("")+
        btn("fitReset","Auto-align")+'</div></div><small>Adjustments start from automatic alignment and apply to this piece in all looks.</small>'+btn("align","Save alignment","solid"))
      function preview(){
        el("fitView").innerHTML=figure(ids.map(id=>id===item.id?{...item,placement}:get(id)))
        paintPhotos(el("fitView"))
      }
      const controls=dialog.querySelectorAll("input")
      controls.forEach(input=>input.oninput=()=>{placement[input.name]=input.valueAsNumber;preview()})
      click("fitReset",()=>{Object.assign(placement,{x:0,y:0,scale:100});controls.forEach(i=>i.value=placement[i.name]);preview()})
      click("align",async()=>{
        const items=data().items.map(p=>p===item?{...p,placement}:p)
        if(await persist({...data(),items})){dialog.close();draw()}
      })
      preview()
    })
    click("allColors",()=>{
      show("Preview a color",'<div class="palette">'+Object.entries(pieceColors).map(([c,hex])=>
        '<button class="bare" data-color="'+c+'"><i style="background:'+hex+'"></i>'+pretty(c)+'</button>').join("")+'</div>')
      dialog.querySelectorAll("[data-color]").forEach(b=>b.onclick=()=>{
        variants[anchor]=b.dataset.color;position=0;dialog.close();draw("Preview in "+view(item))
      })
    })
    click("switch",()=>setMode(isDemo?"current":"example"))
    click("remove",remove);click("style",style);click("saveLook",saveLook)
    click("saved",listLooks);click("similar",alternatives);click("shop",shop)
    click("export",()=>ClosetStore.download(data()))
    click("import",()=>el("restore").click())
    if(el("restore"))el("restore").onchange=restore
  }

  function style(){
    const items=data().items.map(p=>({...p,color:view(p)}))
    const ideas=looks(items,anchor,wish,{limit:8,includeLayer,includeHat,season,occasion,lockedIds:lockedIds.filter(id=>id!==anchor)})
    if(!ideas.length){
      fillGaps(items)
      return
    }
    const idea=ideas[position%ideas.length]
    ids=idea.ids
    variants=Object.fromEntries(Object.entries(variants).filter(([id])=>ids.includes(id)))
    drawIdea(idea,ideas.length)
  }
  function fillGaps(items){
    const fixed=items.find(p=>p.id===anchor)
    const neutral=["white","cream","tan","light blue"].includes(fixed.color)
    const available=items.filter(p=>p.owned||p.id===anchor)
    const additions=[]
    const used=[fixed]
    const find=role=>available.find(p=>slot(p.category)===role)
    const take=(role,category,color,name)=>{
      if(slot(fixed.category)===role)return
      const existing=find(role)
      if(existing){used.push(existing);return}
      const proposed=items.find(p=>slot(p.category)===role)
      if(proposed){used.push(proposed);return}
      const piece={id:uid(),category,color,name,owned:false}
      used.push(piece);additions.push(piece)
    }
    if(slot(fixed.category)!=="dress"){
      if(!["top","bottom"].includes(slot(fixed.category)) && find("dress") && (!find("top")||!find("bottom"))){
        used.push(find("dress"))
      }else{
        take("top","t-shirt",neutral?"navy":"white",neutral?"Navy T-shirt":"White T-shirt")
        take("bottom","pants",neutral?"navy":"tan",neutral?"Navy trousers":"Tan chinos")
      }
    }
    take("shoes","shoes",neutral?"black":"cream",neutral?"Black sneakers":"Cream sneakers")
    show("Finish this outfit",'<div class="ideas">'+figure(used)+'<div>'+used.map(p=>
      '<p>'+esc(p.name)+'<small>'+(p.owned?"Owned":additions.includes(p)?"Suggested":"Wish list")+'</small></p>').join("")+'</div></div>'+
      '<small>Here’s a possible combination. Check the wish list pieces before you buy.</small>'+
      btn("acceptIdea",additions.length?"Add suggestions to wish list":"Preview together","solid"))
    click("acceptIdea",async()=>{
      if(additions.length && !await persist({...data(),items:[...data().items,...additions]}))return
      ids=used.map(p=>p.id)
      variants=Object.fromEntries(Object.entries(variants).filter(([id])=>ids.includes(id)))
      owned=false;filter=""
      dialog.close();draw("Select a wish list piece to shop for it.")
    })
  }
  function drawIdea(idea,count){
    const i=position%count
    position=i+1
    const tag=idea.score!==undefined?" · "+idea.verdict+" ("+idea.score+"/100)":""
    draw("Idea "+position+" of "+count+tag+" · "+idea.reason)
  }
  function show(title,body){
    dialog.innerHTML='<div class="bar"><h1 id="dialogTitle">'+title+'</h1>'+btn("close","Close")+'</div>'+body
    dialog.setAttribute("aria-labelledby","dialogTitle")
    click("close",()=>dialog.close())
    if(!dialog.open)dialog.showModal()
    paintPhotos(dialog)
  }
  function edit(item,key){
    const isNew=!item.id
    const photo=item.photo?'<div class="maskEditor"></div>':""
    show(isNew?"Add piece":"Edit piece",photo+
      '<form id="editForm"><label>Name<input name="name" maxlength="160" required value="'+esc(item.name)+'" placeholder="Olive bomber jacket"></label>'+
      '<div class="pair"><label>Brand / style code<input name="brand" maxlength="64" value="'+esc(item.brand||"")+'"></label><label>Tag size<input name="size" maxlength="16" value="'+esc(item.size||"")+'"></label></div>'+
      '<div class="pair"><label>Type<select name="category">'+Object.keys(names).map(k=>option(k,names[k],item.category===k)).join("")+'</select></label>'+
      '<label>Color<select name="color">'+Object.keys(pieceColors).map(c=>option(c,pretty(c),c===item.color)).join("")+'</select></label></div>'+
      '<label>Collection<select name="collection">'+option("own","Owned",item.owned)+option("wish","Wish list",!item.owned)+'</select></label>'+
      '<label>Product link (optional)<input name="url" type="url" pattern="https://.+" maxlength="4096" placeholder="https://" value="'+esc(item.url||"")+'"></label>'+
      '<small>'+(key==="example"?"Editing example pieces.":"Saves to your personal closet in this browser.")+'</small>'+
      '<div class="bar">'+(isNew?btn("scan","Use scanner"):btn("delete","Delete piece","bare warn"))+'<button class="solid">Save piece</button></div></form>')
    const save=el("editForm").querySelector(".solid")
    const readyMask=item.photo?Cutout.edit(dialog.querySelector(".maskEditor"),item,save):null
    click("scan",()=>{dialog.close();location.hash="identify"})
    click("delete",async()=>{
      if(!confirm("Remove this piece and any saved looks that use it?"))return
      const next={items:data().items.filter(p=>p.id!==item.id),looks:data().looks.filter(l=>!l.ids.includes(item.id))}
      if(await persist(next)){dialog.close();remove()}
    })
    el("editForm").onsubmit=async e=>{
      e.preventDefault()
      const values=Object.fromEntries(new FormData(e.target))
      const {name,category,color,url,collection}=values
      if(!name.trim()){e.target.elements.namedItem("name").focus();return}
      const piece={...item,id:item.id||uid(),name:name.trim(),category,color,url:url.trim(),owned:collection==="own"}
      piece.brand=values.brand.trim();piece.size=values.size.trim()
      if(readyMask){
        const read=await readyMask
        if(read){
          piece.cutout=read()
          if(!piece.cutout)return
          piece.details=await Fabric.fromPiece(piece)
          if(!piece.similarity||piece.photo!==item.photo){
            save.disabled=true
            try{piece.similarity=(await retrieve(piece.photo,piece.category)).feature}
            catch{/* Offline catalog is optional for saving photos. */}
            finally{save.disabled=false}
          }
        }
      }
      const prev=modes[key]
      const items=isNew?[piece,...prev.items]:prev.items.map(p=>p.id===piece.id?piece:p)
      const changedSlot=!isNew && slot(piece.category)!==slot(item.category)
      const saved=changedSlot?prev.looks.filter(l=>!l.ids.includes(item.id)):prev.looks
      if(saved.length!==prev.looks.length && !confirm("Changing the type will remove looks that depend on this piece. Continue?"))return
      if(!await persist({items,looks:saved},key))return
      dialog.close()
      if(key!==mode)setMode(key)
      delete variants[piece.id]
      owned=piece.owned;filter="";put(piece.id)
      draw("Saved in "+(owned?"Owned.":"Wish list."))
      location.hash="closet"
    }
  }
  window.openPiece=async item=>{await ready;edit(item,"current")}
  function saveLook(){
    show("Save look",'<form id="saveForm"><label>Look name<input id="title" maxlength="160" required value="Look '+(data().looks.length+1)+'"></label>'+
      '<small>Includes the color variations on your board.</small><button class="solid">Save</button></form>')
    el("saveForm").onsubmit=async e=>{
      e.preventDefault()
      const name=el("title").value.trim()
      if(!name)return
      const look={name,id:uid(),ids:[anchor,...ids.filter(id=>id!==anchor)],colors:{...variants},worn,closed,press}
      if(await persist({...data(),looks:[look,...data().looks]})){dialog.close();draw("Saved “"+name+"”.")}
    }
  }
  function listLooks(){
    const saved=data().looks
    show("Saved looks",saved.length?saved.map((l,i)=>'<div class="entry"><b>'+esc(l.name)+'<small>'+esc(l.ids.map(id=>get(id)?.name).filter(Boolean).join(", "))+'</small></b>'+btn("wear"+i,"Wear","")+btn("del"+i,"Delete","bare warn")+'</div>').join(""):"<p>Save a look from the outfit board to see it here.</p>")
    saved.forEach((l,i)=>{
      click("wear"+i,()=>{ids=l.ids.slice();anchor=ids[0];variants={...l.colors};worn=l.worn!==false;closed=!!l.closed;press=l.press??55;position=0;dialog.close();draw(l.name)})
      click("del"+i,async()=>{
        if(confirm("Delete this saved look?")&&await persist({...data(),looks:saved.filter(v=>v!==l)})){draw();listLooks()}
      })
    })
  }
  function alternatives(){
    const matches=similar(data().items,anchor).map(get)
    show("Similar pieces","<p>Ranked by type, color, shape, pattern and available tag details.</p>"+
      (matches.length?matches.map((p,i)=>'<div class="entry"><span class="tiny">'+display(p)+'</span><b>'+esc(p.name)+'<small>'+(p.owned?"Owned":"Wish list")+'</small></b>'+btn("swap"+i,"Swap","")+'</div>').join(""):"<p>No alternatives saved for this slot.</p>")+(get(anchor)?.photo?btn("localMatch","Find brand & model locally",""):"")+btn("toShop","Search online",""))
    click("localMatch",()=>identify(get(anchor)?.photo,get(anchor)?.category||"",false))
    matches.forEach((p,i)=>click("swap"+i,()=>{dialog.close();put(p.id);draw()}))
    click("toShop",shop)
  }
  async function retrieve(photo,category){
    const body=Uint8Array.from(atob(photo.split(",")[1]),c=>c.charCodeAt(0))
    const response=await fetch("/match",{method:"POST",headers:{"Content-Type":"image/jpeg","X-Garment":category},body,signal:AbortSignal.timeout(12000)})
    if(!response.ok)throw Error()
    return response.json()
  }
  async function identify(photo,category,scanner){
    show("Local photo matches",'<div class="compare"><img alt="Your garment"><small>Searching on this PC…</small></div>'+
      (category?btn("broaden","Search all categories"):"")+'<div id="candidates" role="status"></div>')
    click("broaden",()=>identify(photo,"",scanner))
    dialog.querySelector(".compare img").src=photo
    const host=el("candidates"),info=dialog.querySelector(".compare small")
    try{
      const {results,count}=await retrieve(photo,category)
      if(!host.isConnected||!dialog.open)return
      info.textContent=(category?names[category]+" · ":"")+count.toLocaleString()+" catalog entries in total. Check the brand and model before buying."
      if(!results.length)host.textContent="No listings for this category."
      for(const [i,r] of results.entries()){
        const amazon=/^B[A-Z0-9]{9}$/.test(r.id)
        const term=amazon?[r.brand,r.code||r.name].join(" "):r.name
        const url=amazon&&r.domain==="amazon.com"?"https://www.amazon.com/dp/"+r.id:"https://www.amazon.com/s?k="+encodeURIComponent(term)
        const card=document.createElement("div")
        card.className="catalogRow"
        card.innerHTML='<img alt=""><div><b>'+esc(r.name)+'</b><small>'+esc(amazon?[r.brand,r.code,"ASIN "+r.id].filter(Boolean).join(" · "):"Myntra catalog ID "+r.id)+'</small><a target="_blank" rel="noopener noreferrer" href="'+esc(url)+'">'+(url.includes("/dp/")?"Try Amazon listing":"Search Amazon")+'</a>'+
          (scanner?btn("apply"+i,"Use search text"):"")+'</div>'
        card.querySelector("img").src="data:image/jpeg;base64,"+r.thumb
        host.append(card)
        click("apply"+i,()=>{
          field.value=term.slice(0,160)
          links();dialog.close();field.focus()
        })
      }
      host.insertAdjacentHTML("beforeend",'<small>Historical references from Fashion Product Images Small and Amazon Berkeley Objects. Listings may no longer be available.</small>')
    }catch{info.textContent="Local catalog unavailable. You can still use the scanner and text searches."}
  }
  click("findModel",()=>identify(canvas.toDataURL("image/jpeg",.94),other.value||suggestions.querySelector("input:checked")?.value||"",true))
  function review(photo,text,category,shade,size){
    show("Visual search",'<img class="review" alt="Image to send" src="'+photo+'"><p>'+esc(text)+'</p><small>Shopify will receive this image and search text. Check the crop for anything private. The results are possible matches.</small>'+btn("confirmPhoto","Send to Shopify","solid")+btn("textOnly","Search by text only"))
    click("confirmPhoto",()=>searchCatalog(text,category,shade,size,photo))
    click("textOnly",()=>searchCatalog(text,category,shade,size))
  }
  async function searchCatalog(text,category,shade,size="",photo=null){
    if(!text){field.focus();return}
    show("Possible matches",'<p>'+esc(text)+'</p><small>US catalog · '+(photo?"Image and description":"Description only")+'. Check the brand, style code and size with the store.</small><div id="offers" role="status">Checking Shopify stores…</div>')
    const offers=el("offers")
    try{
      const response=await fetch(photo?"/visual":"/listings",{method:"POST",headers:{"Content-Type":photo?"application/json":"text/plain"},body:photo?JSON.stringify({query:text,photo:photo.split(",")[1]}):text,signal:AbortSignal.timeout(15000)})
      if(!response.ok)throw Error()
      const rows=await response.json()
      if(!offers.isConnected)return
      const hasSize=r=>size&&r.sizes?.some(v=>v.toLowerCase()===size.toLowerCase())
      const codes=text.toLowerCase().split(/\s+/).filter(v=>v.length>=4&&/\d/.test(v))
      const codeMatch=r=>codes.some(v=>(r.title+" "+new URL(r.url).pathname).toLowerCase().includes(v))
      const score=r=>Number(!!hasSize(r))+3*Number(codeMatch(r))
      rows.sort((a,b)=>score(b)-score(a))
      offers.textContent=rows.length?"":"No listings found. Try a shorter description."
      for(const row of rows){
        const address=new URL(row.url)
        if(address.protocol!=="https:"||address.username||address.password)continue
        const link=document.createElement("a")
        link.className="product"
        link.target="_blank"
        link.rel="noopener noreferrer"
        link.href=row.url
        link.innerHTML="<small>"+esc(address.hostname)+"</small><b>"+esc(row.title)+"</b><span>View product</span>"
        if(row.thumb?.startsWith("https://cdn.shopify.com/")){
          const img=new Image()
          img.alt="";img.referrerPolicy="no-referrer";img.loading="lazy"
          const src=new URL(row.thumb);src.searchParams.set("width","240")
          img.onerror=()=>img.remove();img.src=src.href;link.prepend(img)
        }
        if(row.sizes?.length)link.querySelector("span").textContent=hasSize(row)?"Lists size "+size+" · Check stock":"Sizes listed · "+row.sizes.join(", ")
        if(codeMatch(row))link.querySelector("small").append(" · Code in listing")
        const keep=document.createElement("button")
        keep.className="bare"
        keep.textContent="Save to wish list"
        keep.onclick=()=>edit({name:row.title,category,color:shade,owned:false,url:row.url,size},"current")
        offers.append(link,keep)
      }
    }catch{offers.textContent="Catalog unavailable. Try a retailer search or check again later."}
  }
  const scanArgs=()=>[searchText(),other.value || suggestions.querySelector("input:checked")?.value || "t-shirt",color || "white",el("size").value.trim()]
  click("lookup",()=>searchCatalog(...scanArgs()))
  click("visual",()=>{if(scanned)review(scanned.photo,...scanArgs())})
  function shop(){
    const p=get(anchor)
    const shade=view(p)
    const detail=Fabric.describe(p.details,p.category,shade)
    const words=[p.brand,shade===p.color?p.name:"",p.cutout||shade!==p.color?detail:"",p.size].filter(Boolean).join(" ").split(/\s+/)
    const desc=[...new Set(words)].join(" ").slice(0,160)
    const link=(url,text)=>'<a target="_blank" rel="noopener noreferrer" href="'+esc(url)+'">'+text+'</a>'
    show("Shop piece",'<p>'+esc(desc)+'</p><div class="stack">'+(p.url?link(p.url,"Original product link"):"")+
      link("https://www.amazon.com/s?k="+encodeURIComponent(desc),"Search Amazon")+
      link("https://www.ebay.com/sch/i.html?_nkw="+encodeURIComponent(desc),"Search eBay")+btn("listings","Find product links on Shopify","")+(p.cutout?btn("photoShop","Review photo for visual search",""):"")+'</div><small>Only a confirmed visual search shares a photo with Shopify.</small>')
    click("listings",()=>searchCatalog(desc,p.category,shade,p.size))
    click("photoShop",async()=>{
      const c=document.createElement("canvas")
      const button=el("photoShop")
      await Cutout.paint(c,p,shade)
      if(button.isConnected&&dialog.open)review(Fabric.preview(c),desc,p.category,shade,p.size)
    })
  }
  async function restore(event){
    const file=event.target.files[0]
    event.target.value=""
    if(!file)return
    try{
      const next=ClosetStore.parse(await file.text())
      if(!confirm("Replace your personal closet with "+next.items.length+" pieces and "+next.looks.length+" looks from this backup?"))return
      if(await persist(next,"current"))setMode("current")
    }catch(e){alert(e.message)}
  }
})()
