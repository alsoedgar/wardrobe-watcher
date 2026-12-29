(function () {
  "use strict"

  const DB_NAME = "wardrobe-watcher"
  const DB_VERSION = 2
  const STORE_CLOSET = "closet"
  const STORE_ITEMS = "items"
  const STORE_LOOKS = "looks"
  const STORE_MEDIA = "media"
  const SYNC_CHANNEL = "wardrobe-watcher-sync"

  const tabId = (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function")
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`

  // Per-tab cache of committed hashes so edits only write changed records/media.
  const tabCache = new Map()
  const externalListeners = new Set()
  let listenerChannel = null

  const normKey = key => (key === undefined || key === null ? "current" : String(key))
  const keyPrefix = key => encodeURIComponent(normKey(key))
  const itemKey = (prefix, id) => `${prefix}:${id}`
  const lookKey = (prefix, id) => `${prefix}:${id}`
  const mediaKey = (prefix, id, kind) => `${prefix}:${id}:${kind}`

  // Fast dual 32-bit FNV-1a fingerprint (length + two independent accumulators).
  function fingerprint(value) {
    if (value === undefined) return "u"
    const s = String(value)
    let h1 = 0x811c9dc5
    let h2 = 0x9e3779b9
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i)
      h1 ^= c
      h1 = Math.imul(h1, 0x01000193)
      h2 ^= c + ((i & 0xff) << 1)
      h2 = Math.imul(h2, 0x85ebca6b)
    }
    return `${s.length}:${(h1 >>> 0).toString(16)}:${(h2 >>> 0).toString(16)}`
  }

  function itemMetaCopy(item) {
    const meta = {}
    for (const [k, v] of Object.entries(item)) {
      if (k === "photo" || k === "cutout") continue
      meta[k] = v
    }
    return meta
  }

  function computeItemHashes(item) {
    return {
      metaHash: fingerprint(JSON.stringify(itemMetaCopy(item))),
      photoState: item.photo === undefined ? "u" : item.photo === "" ? "e" : "v",
      photoHash: item.photo ? fingerprint(item.photo) : item.photo === "" ? "e" : "u",
      cutoutState: item.cutout === undefined ? "u" : item.cutout === "" ? "e" : "v",
      cutoutHash: item.cutout ? fingerprint(item.cutout) : item.cutout === "" ? "e" : "u"
    }
  }

  function dataUrlToStoredMedia(dataUrl) {
    if (typeof Blob !== "function" || typeof atob !== "function") return dataUrl
    const comma = dataUrl.indexOf(",")
    if (comma < 0) return dataUrl
    const header = dataUrl.slice(0, comma)
    const match = /^data:([^;,]+);base64$/i.exec(header)
    if (!match) return dataUrl
    const mime = match[1]
    const b64 = dataUrl.slice(comma + 1)
    try {
      const bin = atob(b64)
      const bytes = new Uint8Array(bin.length)
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
      return new Blob([bytes], { type: mime })
    } catch {
      return dataUrl
    }
  }

  async function storedMediaToDataUrl(stored, fallbackMime) {
    if (typeof stored === "string" || stored === undefined || stored === null) return stored
    if (typeof Blob === "function" && stored instanceof Blob) {
      const mime = stored.type || fallbackMime || "application/octet-stream"
      const buffer = await stored.arrayBuffer()
      const bytes = new Uint8Array(buffer)
      if (typeof btoa === "function") {
        let bin = ""
        const chunk = 0x8000
        for (let i = 0; i < bytes.length; i += chunk) {
          bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk))
        }
        return `data:${mime};base64,${btoa(bin)}`
      }
      if (typeof Buffer !== "undefined") {
        return `data:${mime};base64,${Buffer.from(bytes).toString("base64")}`
      }
    }
    return stored
  }

  function openDb() {
    return new Promise((resolve, reject) => {
      const open = indexedDB.open(DB_NAME, DB_VERSION)
      open.onupgradeneeded = () => {
        const db = open.result
        if (!db.objectStoreNames.contains(STORE_CLOSET)) db.createObjectStore(STORE_CLOSET)
        if (!db.objectStoreNames.contains(STORE_ITEMS)) db.createObjectStore(STORE_ITEMS)
        if (!db.objectStoreNames.contains(STORE_LOOKS)) db.createObjectStore(STORE_LOOKS)
        if (!db.objectStoreNames.contains(STORE_MEDIA)) db.createObjectStore(STORE_MEDIA)
      }
      open.onsuccess = () => resolve(open.result)
      open.onerror = () => reject(open.error || new Error("Could not access this browser’s closet."))
    })
  }

  function ensureSyncChannel() {
    if (listenerChannel || typeof BroadcastChannel !== "function") return
    try {
      listenerChannel = new BroadcastChannel(SYNC_CHANNEL)
      listenerChannel.onmessage = event => {
        const msg = event && event.data
        if (!msg || msg.type !== "changed" || msg.tabId === tabId) return
        const changedKey = normKey(msg.key)
        tabCache.delete(changedKey)
        for (const cb of externalListeners) {
          try { cb({ key: changedKey, rev: msg.rev, at: msg.at }) } catch {}
        }
      }
    } catch {
      listenerChannel = null
    }
  }

  function broadcastChange(key, rev) {
    if (typeof BroadcastChannel !== "function") return
    const payload = { type: "changed", key: normKey(key), rev, tabId, at: Date.now() }
    try {
      if (listenerChannel) {
        listenerChannel.postMessage(payload)
      } else {
        const ch = new BroadcastChannel(SYNC_CHANNEL)
        ch.postMessage(payload)
        ch.close()
      }
    } catch {}
  }

  function onExternalChange(callback) {
    if (typeof callback !== "function") throw new TypeError("Callback must be a function.")
    externalListeners.add(callback)
    ensureSyncChannel()
    return () => {
      externalListeners.delete(callback)
      if (!externalListeners.size && listenerChannel) {
        try { listenerChannel.close() } catch {}
        listenerChannel = null
      }
    }
  }

  function isLegacyV1Record(value) {
    return record(value) && value.version !== 2 && Array.isArray(value.items) && Array.isArray(value.looks)
  }

  function buildCacheEntry(rev, validated) {
    const items = new Map()
    for (const item of validated.items) items.set(item.id, computeItemHashes(item))
    const looks = new Map()
    for (const look of validated.looks) looks.set(look.id, fingerprint(JSON.stringify(look)))
    return { rev, items, looks }
  }

  function makeSlimItem(item, prefix) {
    const slim = itemMetaCopy(item)
    if (item.photo !== undefined) {
      if (item.photo === "") slim.photo = ""
      else slim.photoRef = mediaKey(prefix, item.id, "photo")
    }
    if (item.cutout !== undefined) {
      if (item.cutout === "") slim.cutout = ""
      else slim.cutoutRef = mediaKey(prefix, item.id, "cutout")
    }
    return slim
  }

  function prepareMediaPayloads(items, prevCache, forceFull) {
    const encoded = new Map()
    for (const item of items) {
      const hashes = computeItemHashes(item)
      const prev = !forceFull && prevCache ? prevCache.items.get(item.id) : undefined
      if (item.photo && (!prev || prev.photoHash !== hashes.photoHash)) {
        encoded.set(`${item.id}:photo`, dataUrlToStoredMedia(item.photo))
      }
      if (item.cutout && (!prev || prev.cutoutHash !== hashes.cutoutHash)) {
        encoded.set(`${item.id}:cutout`, dataUrlToStoredMedia(item.cutout))
      }
    }
    return encoded
  }

  async function commitNormalized(db, key, validated, forceFull = false) {
    const ck = normKey(key)
    const prefix = keyPrefix(ck)
    const prevCache = !forceFull ? tabCache.get(ck) : undefined
    const encodedMedia = prepareMediaPayloads(validated.items, prevCache, forceFull)
    const nextItemIds = validated.items.map(item => item.id)
    const nextLookIds = validated.looks.map(look => look.id)
    const nextItemSet = new Set(nextItemIds)
    const nextLookSet = new Set(nextLookIds)

    const result = await new Promise((resolve, reject) => {
      let stale = false
      let nextRev = 1
      const tx = db.transaction([STORE_CLOSET, STORE_ITEMS, STORE_LOOKS, STORE_MEDIA], "readwrite")
      const closetStore = tx.objectStore(STORE_CLOSET)
      const itemsStore = tx.objectStore(STORE_ITEMS)
      const looksStore = tx.objectStore(STORE_LOOKS)
      const mediaStore = tx.objectStore(STORE_MEDIA)

      const metaReq = closetStore.get(ck)
      metaReq.onsuccess = () => {
        const existing = metaReq.result
        const existingRev = existing && existing.version === 2 && Number.isInteger(existing.rev) ? existing.rev : 0
        if (!forceFull && prevCache && existing && existing.version === 2 && existingRev !== prevCache.rev) {
          stale = true
          try { tx.abort() } catch {}
          return
        }
        const isFreshOrLegacy = forceFull || !prevCache || !existing || existing.version !== 2
        nextRev = existingRev + 1

        // Delete removed items and their media.
        const prevItemIds = existing && existing.version === 2 && Array.isArray(existing.itemIds)
          ? existing.itemIds
          : prevCache ? Array.from(prevCache.items.keys()) : []
        for (const id of prevItemIds) {
          if (!nextItemSet.has(id)) {
            itemsStore.delete(itemKey(prefix, id))
            mediaStore.delete(mediaKey(prefix, id, "photo"))
            mediaStore.delete(mediaKey(prefix, id, "cutout"))
          }
        }

        // Write changed/new items and media only.
        for (const item of validated.items) {
          const hashes = computeItemHashes(item)
          const prev = !isFreshOrLegacy ? prevCache.items.get(item.id) : undefined
          const metaChanged = !prev || prev.metaHash !== hashes.metaHash
          const photoChanged = !prev || prev.photoHash !== hashes.photoHash
          const cutoutChanged = !prev || prev.cutoutHash !== hashes.cutoutHash

          if (metaChanged || photoChanged || cutoutChanged) {
            itemsStore.put(makeSlimItem(item, prefix), itemKey(prefix, item.id))
          }
          if (photoChanged) {
            if (item.photo) {
              const payload = encodedMedia.has(`${item.id}:photo`)
                ? encodedMedia.get(`${item.id}:photo`)
                : dataUrlToStoredMedia(item.photo)
              mediaStore.put(payload, mediaKey(prefix, item.id, "photo"))
            } else if (prev && prev.photoHash && prev.photoHash !== "u" && prev.photoHash !== "e") {
              mediaStore.delete(mediaKey(prefix, item.id, "photo"))
            }
          }
          if (cutoutChanged) {
            if (item.cutout) {
              const payload = encodedMedia.has(`${item.id}:cutout`)
                ? encodedMedia.get(`${item.id}:cutout`)
                : dataUrlToStoredMedia(item.cutout)
              mediaStore.put(payload, mediaKey(prefix, item.id, "cutout"))
            } else if (prev && prev.cutoutHash && prev.cutoutHash !== "u" && prev.cutoutHash !== "e") {
              mediaStore.delete(mediaKey(prefix, item.id, "cutout"))
            }
          }
        }

        // Delete removed looks.
        const prevLookIds = existing && existing.version === 2 && Array.isArray(existing.lookIds)
          ? existing.lookIds
          : prevCache ? Array.from(prevCache.looks.keys()) : []
        for (const id of prevLookIds) {
          if (!nextLookSet.has(id)) looksStore.delete(lookKey(prefix, id))
        }

        // Write changed/new looks only.
        for (const look of validated.looks) {
          const lookHash = fingerprint(JSON.stringify(look))
          const prevHash = !isFreshOrLegacy ? prevCache.looks.get(look.id) : undefined
          if (!prevHash || prevHash !== lookHash) {
            looksStore.put(look, lookKey(prefix, look.id))
          }
        }

        closetStore.put({
          version: 2,
          rev: nextRev,
          updatedAt: Date.now(),
          itemIds: nextItemIds,
          lookIds: nextLookIds
        }, ck)
      }

      tx.oncomplete = () => resolve({ stale: false, rev: nextRev })
      tx.onabort = () => {
        if (stale) resolve({ stale: true, rev: 0 })
        else reject(tx.error || new Error("Could not access this browser’s closet."))
      }
      tx.onerror = () => {
        if (!stale) reject(tx.error || new Error("Could not access this browser’s closet."))
      }
    })

    if (result.stale && !forceFull) {
      tabCache.delete(ck)
      return commitNormalized(db, ck, validated, true)
    }
    return result.rev
  }

  async function read(key = "current") {
    const ck = normKey(key)
    const prefix = keyPrefix(ck)
    const db = await openDb()
    try {
      const snapshot = await new Promise((resolve, reject) => {
        const tx = db.transaction([STORE_CLOSET, STORE_ITEMS, STORE_LOOKS, STORE_MEDIA], "readonly")
        const closetStore = tx.objectStore(STORE_CLOSET)
        const itemsStore = tx.objectStore(STORE_ITEMS)
        const looksStore = tx.objectStore(STORE_LOOKS)
        const mediaStore = tx.objectStore(STORE_MEDIA)

        let meta
        const slimItems = []
        const rawLooks = []
        const mediaEntries = new Map()

        const metaReq = closetStore.get(ck)
        metaReq.onsuccess = () => {
          meta = metaReq.result
          if (!meta || isLegacyV1Record(meta) || meta.version !== 2) return
          const itemIds = Array.isArray(meta.itemIds) ? meta.itemIds : []
          const lookIds = Array.isArray(meta.lookIds) ? meta.lookIds : []

          itemIds.forEach((id, idx) => {
            const req = itemsStore.get(itemKey(prefix, id))
            req.onsuccess = () => {
              const slim = req.result
              slimItems[idx] = slim
              if (!slim) return
              if (slim.photoRef) {
                const mReq = mediaStore.get(slim.photoRef)
                mReq.onsuccess = () => mediaEntries.set(slim.photoRef, mReq.result)
              }
              if (slim.cutoutRef) {
                const mReq = mediaStore.get(slim.cutoutRef)
                mReq.onsuccess = () => mediaEntries.set(slim.cutoutRef, mReq.result)
              }
            }
          })

          lookIds.forEach((id, idx) => {
            const req = looksStore.get(lookKey(prefix, id))
            req.onsuccess = () => { rawLooks[idx] = req.result }
          })
        }

        tx.oncomplete = () => resolve({ meta, slimItems, rawLooks, mediaEntries })
        tx.onabort = () => reject(tx.error || new Error("Could not access this browser’s closet."))
        tx.onerror = () => reject(tx.error || new Error("Could not access this browser’s closet."))
      })

      const { meta, slimItems, rawLooks, mediaEntries } = snapshot
      if (!meta) {
        tabCache.delete(ck)
        return undefined
      }

      // Seamless v1 -> v2 migration without losing any data.
      if (isLegacyV1Record(meta)) {
        let migrated = meta
        try {
          migrated = validate(meta)
          const rev = await commitNormalized(db, ck, migrated, true)
          tabCache.set(ck, buildCacheEntry(rev, migrated))
          broadcastChange(ck, rev)
        } catch {
          // If migration write fails (e.g. quota), still return legacy data intact.
        }
        return migrated
      }

      if (meta.version !== 2) {
        tabCache.delete(ck)
        return undefined
      }

      const items = []
      for (const slim of slimItems) {
        if (!slim) continue
        const item = {}
        for (const [k, v] of Object.entries(slim)) {
          if (k === "photoRef" || k === "cutoutRef") continue
          item[k] = v
        }
        if (slim.photoRef) {
          const raw = mediaEntries.get(slim.photoRef)
          const dataUrl = await storedMediaToDataUrl(raw, "image/jpeg")
          if (dataUrl !== undefined) item.photo = dataUrl
        }
        if (slim.cutoutRef) {
          const raw = mediaEntries.get(slim.cutoutRef)
          const dataUrl = await storedMediaToDataUrl(raw, "image/png")
          if (dataUrl !== undefined) item.cutout = dataUrl
        }
        items.push(item)
      }

      const looks = rawLooks.filter(Boolean)
      const data = { items, looks }
      tabCache.set(ck, buildCacheEntry(Number.isInteger(meta.rev) ? meta.rev : 0, data))
      return data
    } finally {
      try { db.close() } catch {}
    }
  }

  async function write(data, key = "current") {
    const ck = normKey(key)
    const validated = validate(data)
    const db = await openDb()
    let rev
    try {
      rev = await commitNormalized(db, ck, validated, false)
    } finally {
      try { db.close() } catch {}
    }
    tabCache.set(ck, buildCacheEntry(rev, validated))
    broadcastChange(ck, rev)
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
      if (embedding !== undefined && (!Array.isArray(embedding) || ![192, 768, 1280].includes(embedding.length)
        || !embedding.every(Number.isFinite))) throw error
      const piece = { id, name, category, color, owned }
      if (item.similarity !== undefined) {
        if (!Array.isArray(item.similarity) || item.similarity.length !== 192 || !item.similarity.every(Number.isFinite)) throw error
        piece.similarity = item.similarity
      }
      for (const [key, limit] of [["brand", 64], ["size", 16]]) {
        if (item[key] === undefined) continue
        if (typeof item[key] !== "string" || item[key].length > limit) throw error
        piece[key] = item[key]
      }
      if (item.details) {
        const { pattern, colors, shape, texture } = item.details
        if (typeof pattern !== "string" || pattern.length > 32 || !Array.isArray(colors) || colors.length > 3 || !colors.every(validColor) ||
          !Array.isArray(shape) || shape.length !== 5 || !Array.isArray(texture) || texture.length !== 2 ||
          ![...shape, ...texture].every(n => Number.isFinite(n) && n >= 0 && n <= 1)) throw error
        piece.details = { pattern, colors, shape, texture }
      }
      if (url !== undefined) piece.url = url
      if (photo !== undefined) piece.photo = photo
      if (item.cutout !== undefined) {
        if (!photo || typeof item.cutout !== "string" || item.cutout.length > 8_000_000 ||
            !/^data:image\/png;base64,[A-Za-z0-9+/]+=*$/.test(item.cutout)) throw error
        piece.cutout = item.cutout
        if (item.placement !== undefined) {
          const { scale, x, y } = item.placement || {}
          if (![scale, x, y].every(Number.isFinite) || scale < 60 || scale > 150 || Math.abs(x) > 40 || Math.abs(y) > 40) throw error
          piece.placement = { scale, x, y }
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
      const press = Number.isInteger(look.press) && look.press >= 0 && look.press <= 100 ? look.press : 55
      return { id, name, ids, colors, worn: look.worn !== false, closed: look.closed === true, press }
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

  const api = { read, write, download, parse, validate, onExternalChange }
  globalThis.ClosetStore = api
  if (typeof module !== "undefined" && module.exports) module.exports = api
})()
