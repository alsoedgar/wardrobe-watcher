const test = require("node:test")
const assert = require("node:assert/strict")
const { slot, looks, similar } = require("./wardrobe-engine.js")
const piece = (id, category, color, owned = true, embedding) =>
  ({ id, category, color, name: id, owned, embedding })

const closet = [
  piece("tee", "t-shirt", "red"),
  piece("jeans", "pants", "navy"),
  piece("skirt", "skirt", "purple"),
  piece("boots", "shoes", "black"),
  piece("gown", "dress", "blue"),
  piece("cap", "hat", "white"),
  piece("jacket", "outwear", "olive")
]

test("browser global and CommonJS share the same slot mapping", () => {
  assert.equal(globalThis.ClosetEngine.slot, slot)
  assert.deepEqual(["shirt", "t-shirt", "longsleeve", "pants", "shorts", "skirt",
    "outwear", "hat", "dress", "shoes", "unknown"].map(slot),
  ["top", "top", "top", "bottom", "bottom", "bottom",
    "layer", "hat", "dress", "shoes", undefined])
})

test("only complete outfits appear, with better coordinated colors first", () => {
  const results = looks(closet, "tee")
  assert.deepEqual(results.map(look => look.ids), [
    ["tee", "jeans", "boots"], ["tee", "skirt", "boots"]
  ])
  assert.match(results[0].reason, /red/)
  assert.deepEqual(looks(closet, "gown").map(look => look.ids), [["gown", "boots"]])
  assert.deepEqual(looks(closet.filter(item => item.id !== "boots"), "tee"), [])
  assert.deepEqual(looks([closet[0], closet[3], closet[4]], "tee"), [])
  assert.deepEqual(looks(closet, "missing"), [])
})

test("hats, layers and shoes can each anchor either shape", () => {
  for (const anchor of ["cap", "jacket", "boots"]) {
    const results = looks(closet, anchor)
    assert.equal(results.length, 3)
    assert.equal(new Set(results.map(look => look.ids.slice().sort().join(","))).size, 3)
    for (const { ids } of results) {
      assert.ok(ids.includes(anchor) && ids.includes("boots"))
      assert.equal(ids.includes("cap"), anchor === "cap")
      assert.equal(ids.includes("jacket"), anchor === "jacket")
      assert.equal(ids.includes("gown"), !ids.includes("tee"))
      assert.equal(new Set(ids).size, ids.length)
    }
  }
})

test("the anchor can be wished for, but a second wishlist item is never included", () => {
  const items = [
    piece("top", "shirt", "white", false), piece("bottom", "shorts", "blue", false),
    piece("shoes", "shoes", "cream"), piece("owned", "pants", "black")
  ]
  assert.deepEqual(looks(items, "shoes"), [])
  for (const mode of [true, false]) {
    assert.deepEqual(looks(items, "top", mode).map(look => look.ids), [["top", "owned", "shoes"]])
  }
  assert.deepEqual(looks(items, "shoes", true).map(look => look.ids), [["shoes", "top", "owned"]])
})

test("many wishlist candidates cannot remove the only owned option from the shortlist", () => {
  const items = Array.from({ length: 100 }, (_, i) => piece(String(i), "shirt", "white", false))
  items.push(piece("skirt", "skirt", "red"), piece("only", "t-shirt", "green"),
    piece("heel", "shoes", "black", false))
  assert.deepEqual(looks(items, "skirt", true).map(look => look.ids), [["skirt", "only", "heel"]])
  assert.equal(looks([...closet, ...items], "tee", true).length, 3)
})

test("similarity ranks by slot, category, cosine and optionally color", () => {
  const items = [
    piece("anchor", "shirt", "blue", true, [1, 0]),
    piece("wrong", "dress", "blue", true, [1, 0]),
    piece("sleeves", "longsleeve", "blue", true, [1, 0]),
    piece("shape", "shirt", "pink", false, [1, 0]),
    piece("palette", "shirt", "blue", true, [40, 30]),
    piece("related", "shirt", "light blue"),
    piece("other", "shirt", "yellow", true, [0, 0])
  ]
  assert.deepEqual(similar(items, "anchor"), ["palette", "shape", "related", "other"])
  assert.deepEqual(similar(items, "anchor", true), ["shape", "palette", "related", "other"])
  assert.deepEqual(similar(items.slice(0, 3), "anchor"), ["sleeves"])
  assert.deepEqual(similar(items, "missing"), [])
})
