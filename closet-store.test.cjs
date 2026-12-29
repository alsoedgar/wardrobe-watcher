const test = require("node:test")
const assert = require("node:assert/strict")
require("./pieces.js")
require("./wardrobe-engine.js")
const ClosetStore = require("./closet-store.js")

const JPEG_DATA_URL = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD="
const JPEG_DATA_URL_2 = "data:image/jpeg;base64,/9j/2wBDAAgGBgcGBQgHBwcJCQgKDBQ="
const PNG_DATA_URL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
const vec192 = (fill = 0.25) => Array.from({ length: 192 }, (_, i) => (i % 2 === 0 ? fill : -fill))

function createFakeIndexedDB() {
  const stores = new Map()
  let version = 0
  const ops = []

  function ensureStore(name) {
    if (!stores.has(name)) stores.set(name, new Map())
    return stores.get(name)
  }

  function makeTx(names, mode) {
    const list = Array.isArray(names) ? names : [names]
    let aborted = false
    let completed = false
    const tx = {
      error: null,
      oncomplete: null,
      onabort: null,
      onerror: null,
      abort() {
        aborted = true
        queueMicrotask(() => {
          if (!completed) {
            completed = true
            tx.onabort?.()
          }
        })
      },
      objectStore(name) {
        if (!list.includes(name)) throw new Error(`Store ${name} not in transaction`)
        const map = ensureStore(name)
        return {
          get(key) {
            ops.push({ op: "get", store: name, key, mode })
            const req = { result: undefined, onsuccess: null, onerror: null }
            queueMicrotask(() => {
              if (aborted) return
              req.result = map.has(key) ? structuredClone(map.get(key)) : undefined
              req.onsuccess?.()
            })
            return req
          },
          put(value, key) {
            if (mode !== "readwrite") throw new Error("Readonly tx")
            ops.push({ op: "put", store: name, key, value, mode })
            const req = { result: key, onsuccess: null, onerror: null }
            map.set(key, structuredClone(value))
            queueMicrotask(() => {
              if (aborted) return
              req.onsuccess?.()
            })
            return req
          },
          delete(key) {
            if (mode !== "readwrite") throw new Error("Readonly tx")
            ops.push({ op: "delete", store: name, key, mode })
            const req = { result: undefined, onsuccess: null, onerror: null }
            map.delete(key)
            queueMicrotask(() => {
              if (aborted) return
              req.onsuccess?.()
            })
            return req
          }
        }
      }
    }
    // Complete after nested microtask callbacks settle.
    setTimeout(() => {
      if (!aborted && !completed) {
        completed = true
        tx.oncomplete?.()
      }
    }, 5)
    return tx
  }

  const fakeDb = {
    get objectStoreNames() {
      return { contains: name => stores.has(name) }
    },
    createObjectStore(name) {
      ensureStore(name)
      return { name }
    },
    transaction: makeTx,
    close() {}
  }

  const fakeIDB = {
    open(_name, targetVersion) {
      const req = { result: fakeDb, onupgradeneeded: null, onsuccess: null, onerror: null, error: null }
      queueMicrotask(() => {
        if (targetVersion > version) {
          version = targetVersion
          req.onupgradeneeded?.()
        }
        req.onsuccess?.()
      })
      return req
    }
  }

  return { fakeIDB, stores, ops, seedV1(key, data) { version = 1; ensureStore("closet").set(key, structuredClone(data)) } }
}

test("browser global and CommonJS export ClosetStore API", () => {
  assert.equal(globalThis.ClosetStore, ClosetStore)
  for (const fn of ["read", "write", "download", "parse", "validate", "onExternalChange"]) {
    assert.equal(typeof ClosetStore[fn], "function")
  }
})

test("parse and validate accept full optional fields and round-trip JSON", () => {
  const backup = {
    items: [
      {
        id: "shirt_1",
        name: "Oxford Shirt",
        category: "shirt",
        color: "navy",
        owned: true,
        url: "https://example.com/oxford",
        photo: JPEG_DATA_URL,
        cutout: PNG_DATA_URL,
        placement: { scale: 105, x: -4, y: 12 },
        brand: "North Loom",
        size: "M",
        details: {
          pattern: "vertical stripe",
          colors: ["navy", "white"],
          shape: [0.2, 0.4, 0.6, 0.8, 1],
          texture: [0.3, 0.7]
        },
        embedding: vec192(0.1),
        similarity: vec192(0.2)
      },
      {
        id: "boots_1",
        name: "Chelsea Boots",
        category: "shoes",
        color: "black",
        owned: false,
        url: "",
        photo: ""
      }
    ],
    looks: [
      {
        id: "look_1",
        name: "Weekday",
        ids: ["shirt_1", "boots_1"],
        colors: { shirt_1: "olive", boots_1: "black" },
        worn: true,
        closed: true,
        press: 70
      }
    ]
  }

  const parsed = ClosetStore.parse(JSON.stringify(backup))
  assert.equal(parsed.items.length, 2)
  assert.deepEqual(parsed.items[0].placement, { scale: 105, x: -4, y: 12 })
  assert.equal(parsed.items[0].brand, "North Loom")
  assert.equal(parsed.items[0].size, "M")
  assert.deepEqual(parsed.items[0].details.colors, ["navy", "white"])
  // Look colors equal to the base piece color are omitted cleanly.
  assert.deepEqual(parsed.looks[0].colors, { shirt_1: "olive" })
  assert.equal(parsed.looks[0].closed, true)
  assert.equal(parsed.looks[0].press, 70)

  const roundTripped = ClosetStore.parse(JSON.stringify(parsed))
  assert.deepEqual(roundTripped, parsed)
})

test("parse rejects malformed JSON, invalid URLs, duplicate IDs, and bad embeddings", () => {
  assert.throws(() => ClosetStore.parse("{bad json"), /Could not read/)
  assert.throws(() => ClosetStore.validate({ items: [] }), /items and looks/)

  const base = { id: "a1", name: "Tee", category: "t-shirt", color: "white", owned: true }

  for (const badUrl of [
    "http://example.com/item",
    "javascript:alert(1)",
    "https://user:pass@example.com/item",
    "https://example.com/" + "a".repeat(4096)
  ]) {
    assert.throws(() => ClosetStore.validate({ items: [{ ...base, url: badUrl }], looks: [] }))
  }

  // Duplicate IDs
  assert.throws(() => ClosetStore.validate({ items: [base, base], looks: [] }))
  // Prototype-polluting ID
  assert.throws(() => ClosetStore.validate({ items: [{ ...base, id: "toString" }], looks: [] }))
  assert.throws(() => ClosetStore.validate({ items: [{ ...base, id: "prototype" }], looks: [] }))

  // Bad embeddings and similarity vectors
  assert.throws(() => ClosetStore.validate({ items: [{ ...base, embedding: [1, 2, 3] }], looks: [] }))
  const nanVec = vec192()
  nanVec[5] = Number.NaN
  assert.throws(() => ClosetStore.validate({ items: [{ ...base, embedding: nanVec }], looks: [] }))
  assert.throws(() => ClosetStore.validate({ items: [{ ...base, similarity: [0.5] }], looks: [] }))

  // Cutout without photo or invalid placement
  assert.throws(() => ClosetStore.validate({ items: [{ ...base, cutout: PNG_DATA_URL }], looks: [] }))
  assert.throws(() => ClosetStore.validate({
    items: [{ ...base, photo: JPEG_DATA_URL, cutout: PNG_DATA_URL, placement: { scale: 200, x: 0, y: 0 } }],
    looks: []
  }))

  // Bad look references / duplicate IDs / invalid press defaults cleanly
  assert.throws(() => ClosetStore.validate({
    items: [base],
    looks: [{ id: "l1", name: "Look", ids: ["missing"], colors: {} }]
  }))
  assert.throws(() => ClosetStore.validate({
    items: [base],
    looks: [{ id: "l1", name: "Look", ids: ["a1", "a1"], colors: {} }]
  }))
  const defaultPress = ClosetStore.validate({
    items: [base],
    looks: [{ id: "l1", name: "Look", ids: ["a1"], colors: {}, press: 999 }]
  })
  assert.equal(defaultPress.looks[0].press, 55)
})

test("IndexedDB v2 migrates v1 seamlessly, uses diff-based writes, and cleans deleted media", async () => {
  const prevIDB = globalThis.indexedDB
  const { fakeIDB, stores, ops, seedV1 } = createFakeIndexedDB()
  globalThis.indexedDB = fakeIDB
  const key = "test-v2-closet"

  try {
    const v1Data = {
      items: [
        { id: "p1", name: "Jacket", category: "outwear", color: "olive", owned: true, photo: JPEG_DATA_URL, cutout: PNG_DATA_URL },
        { id: "p2", name: "Boots", category: "shoes", color: "black", owned: true, photo: JPEG_DATA_URL_2 }
      ],
      looks: [
        { id: "l1", name: "Autumn", ids: ["p1", "p2"], colors: { p1: "navy" }, worn: true, closed: false, press: 55 }
      ]
    }
    seedV1(key, v1Data)

    // First read migrates v1 -> v2 without losing any data.
    const migrated = await ClosetStore.read(key)
    assert.deepEqual(migrated, v1Data)
    assert.equal(stores.get("closet").get(key).version, 2)
    assert.equal(stores.get("items").size, 2)
    assert.equal(stores.get("looks").size, 1)
    assert.equal(stores.get("media").size, 3)

    // Slim item records must NOT inline base64 strings.
    const slimP1 = stores.get("items").get(`${encodeURIComponent(key)}:p1`)
    assert.equal(slimP1.photo, undefined)
    assert.equal(slimP1.cutout, undefined)
    assert.ok(slimP1.photoRef)
    assert.ok(slimP1.cutoutRef)

    // Renaming p1 should only write p1's item record and closet meta — NO media puts!
    ops.length = 0
    const renamed = structuredClone(migrated)
    renamed.items[0].name = "Waxed Jacket"
    await ClosetStore.write(renamed, key)
    assert.equal(ops.filter(o => o.op === "put" && o.store === "media").length, 0)
    assert.equal(ops.filter(o => o.op === "put" && o.store === "items").length, 1)
    assert.equal(ops.filter(o => o.op === "put" && o.store === "looks").length, 0)

    // Deleting p1 and look l1 removes their item, look, and media records.
    ops.length = 0
    const pruned = { items: [renamed.items[1]], looks: [] }
    await ClosetStore.write(pruned, key)
    assert.equal(stores.get("items").size, 1)
    assert.equal(stores.get("looks").size, 0)
    assert.equal(stores.get("media").size, 1)

    const reloaded = await ClosetStore.read(key)
    assert.deepEqual(reloaded, pruned)
  } finally {
    globalThis.indexedDB = prevIDB
  }
})

test("onExternalChange registers and unsubscribes cleanly without throwing", () => {
  assert.throws(() => ClosetStore.onExternalChange("not-a-fn"), TypeError)
  const unsub = ClosetStore.onExternalChange(() => {})
  assert.equal(typeof unsub, "function")
  unsub()
})
