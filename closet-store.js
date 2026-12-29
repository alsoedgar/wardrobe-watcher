(function () {
  "use strict"

  // One record keeps the pieces and all outfit references in the same transaction.
  async function access(data, key = "current") {
    const db = await new Promise((resolve, reject) => {
      const open = indexedDB.open("wardrobe-watcher", 1)
      open.onupgradeneeded = () => open.result.createObjectStore("closet")
      open.onsuccess = () => resolve(open.result)
      open.onerror = () => reject(open.error)
    })
    return new Promise((resolve, reject) => {
      const tx = db.transaction("closet", data ? "readwrite" : "readonly")
      db.close() // Existing transactions will finish before the connection closes.
      const store = tx.objectStore("closet")
      const request = data ? store.put(data, key) : store.get(key)
      tx.oncomplete = () => resolve(data ? undefined : request.result)
      tx.onabort = () => reject(tx.error || new Error("Could not access this browser’s closet."))
    })
  }

  const record = value => value !== null && typeof value === "object" && !Array.isArray(value)
  const validId = id => typeof id === "string" && /^[A-Za-z0-9_-]{1,80}$/.test(id)
    && !(id in Object.prototype) && id !== "prototype"
  const validName = name => typeof name === "string" && name.trim() && name.length <= 160
  const validColor = color => typeof color === "string" && Object.hasOwn(globalThis.pieceColors, color)

  function validUrl(url) {
    if (typeof url !== "string" || url.length > 4096 || !/^https:\/\//i.test(url)) return false
    try {
      const parsed = new URL(url)
      return !parsed.username && !parsed.password
    } catch { return false }
  }

  function validate(data) {
    if (!record(data) || !Array.isArray(data.items) || !Array.isArray(data.looks)) {
      throw new Error("Choose a Wardrobe Watcher backup with items and looks.")
    }
    const byId = new Map()
    const items = data.items.map((item, i) => {
      const error = new Error(`Check the details of piece ${i + 1} in the backup.`)
      if (!record(item)) throw error
      const { id, name, category, color, owned, url, photo, embedding } = item
      if (!validId(id) || byId.has(id) || !validName(name) || !globalThis.ClosetEngine.slot(category)
        || !validColor(color) || typeof owned !== "boolean") throw error
      if (url !== undefined && url !== "" && !validUrl(url)) throw error
      if (photo !== undefined && photo !== "" && (typeof photo !== "string" || photo.length > 8_000_000
        || !/^data:image\/jpeg;base64,[A-Za-z0-9+/]+={0,2}$/.test(photo))) throw error
      if (embedding !== undefined && (!Array.isArray(embedding) || embedding.length !== 192
        || !embedding.every(Number.isFinite))) throw error
      const piece = { id, name, category, color, owned }
      if(item.similarity!==undefined){
        if(!Array.isArray(item.similarity)||item.similarity.length!==192||!item.similarity.every(Number.isFinite))throw error
        piece.similarity=item.similarity
      }
      for(const [key,limit] of [["brand",64],["size",16]]){
        if(item[key]===undefined)continue
        if(typeof item[key]!=="string"||item[key].length>limit)throw error
        piece[key]=item[key]
      }
      if(item.details){
        const {pattern,colors,shape,texture}=item.details
        if(typeof pattern!=="string"||pattern.length>32||!Array.isArray(colors)||colors.length>3||!colors.every(validColor)||
          !Array.isArray(shape)||shape.length!==5||!Array.isArray(texture)||texture.length!==2||
          ![...shape,...texture].every(n=>Number.isFinite(n)&&n>=0&&n<=1))throw error
        piece.details={pattern,colors,shape,texture}
      }
      if (url !== undefined) piece.url = url
      if (photo !== undefined) piece.photo = photo
      if (item.cutout !== undefined) {
        if (!photo || typeof item.cutout !== "string" || item.cutout.length>8_000_000 ||
            !/^data:image\/png;base64,[A-Za-z0-9+/]+=*$/.test(item.cutout)) throw error
        piece.cutout=item.cutout
        if(item.placement!==undefined){
          const {scale,x,y}=item.placement||{}
          if(![scale,x,y].every(Number.isFinite)||scale<60||scale>150||Math.abs(x)>40||Math.abs(y)>40)throw error
          piece.placement={scale,x,y}
        }
      }
      if (embedding !== undefined) piece.embedding = embedding
      byId.set(id, piece)
      return piece
    })

    const seen = new Set()
    const looks = data.looks.map((look, i) => {
      const error = new Error(`Check the pieces and colors in saved look ${i + 1}.`)
      if (!record(look)) throw error
      const { id, name, ids } = look
      if (!validId(id) || seen.has(id) || !validName(name) || !Array.isArray(ids) || !ids.length
        || new Set(ids).size !== ids.length || !ids.every(key => byId.has(key)) || !record(look.colors)) throw error
      seen.add(id)
      const colors = {}
      for (const [key, color] of Object.entries(look.colors)) {
        if (!ids.includes(key) || !validColor(color)) throw error
        if (color !== byId.get(key).color) colors[key] = color
      }
      const press=Number.isInteger(look.press)&&look.press>=0&&look.press<=100?look.press:55
      return { id, name, ids, colors, worn:look.worn!==false, closed:look.closed===true,press }
    })
    return { items, looks }
  }

  function parse(text) {
    let data
    try { data = JSON.parse(text) }
    catch { throw new Error("Could not read this file. Choose a JSON closet backup.") }
    return validate(data)
  }

  function download(data) {
    const file = new Blob([JSON.stringify(data)], { type: "application/json" })
    const link = document.createElement("a")
    link.href = URL.createObjectURL(file)
    link.download = "wardrobe-watcher.json"
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 30_000)
  }

  globalThis.ClosetStore = { read: key => access(undefined,key), write: async (data,key) => access(validate(data),key), download, parse }
})()
