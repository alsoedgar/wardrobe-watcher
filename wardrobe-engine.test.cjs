const test = require("node:test")
const assert = require("node:assert/strict")
const { slot, looks, similar, colorHarmony, evaluateLook } = require("./wardrobe-engine.js")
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

test("colorHarmony detects neutral, tonal, bold, low-contrast and clashing pairs", () => {
  const neutralPair = colorHarmony("white", "navy")
  assert.ok(neutralPair.score >= 85)
  assert.equal(neutralPair.warning, null)

  const tonalPair = colorHarmony("blue", "light blue")
  assert.ok(tonalPair.score >= 85)
  assert.equal(tonalPair.label, "Tonal")
  assert.equal(tonalPair.warning, null)

  const boldPair = colorHarmony("blue", "orange")
  assert.equal(boldPair.label, "Bold contrast")
  assert.equal(boldPair.warning, null)

  const navyBlack = colorHarmony("navy", "black")
  assert.ok(navyBlack.warning && /navy/i.test(navyBlack.warning) && /black/i.test(navyBlack.warning))

  for (const [a, b] of [["red", "green"], ["orange", "purple"], ["teal", "burgundy"], ["pink", "orange"]]) {
    const clash = colorHarmony(a, b)
    assert.ok(clash.score <= 50, `${a} + ${b} expected low score, got ${clash.score}`)
    assert.ok(clash.warning, `${a} + ${b} expected a warning`)
  }

  const closeHex = colorHarmony("#b44236", "#c96a38")
  assert.equal(closeHex.label, "Close tones")
  assert.ok(closeHex.warning)

  const pinkRed = colorHarmony("pink", "red")
  assert.ok(pinkRed.warning)
})

test("evaluateLook scores strong neutral, tonal, bold, clash and pattern combos", () => {
  const strongNeutral = evaluateLook([
    piece("top", "shirt", "white"),
    piece("pants", "pants", "navy"),
    piece("shoes", "shoes", "tan")
  ])
  assert.ok(strongNeutral.score >= 85)
  assert.equal(strongNeutral.verdict, "Strong match")
  assert.equal(strongNeutral.warnings.length, 0)
  assert.ok(strongNeutral.reasons.length > 0)

  const tonal = evaluateLook([
    piece("top", "shirt", "light blue"),
    piece("pants", "pants", "blue"),
    piece("shoes", "shoes", "white")
  ])
  assert.ok(tonal.score >= 85)
  assert.equal(tonal.verdict, "Strong match")
  assert.ok(tonal.reasons.some(r => /tonal/i.test(r)))

  const bold = evaluateLook([
    piece("top", "shirt", "blue"),
    piece("pants", "pants", "orange"),
    piece("shoes", "shoes", "white")
  ])
  assert.equal(bold.verdict, "Bold contrast")
  assert.equal(bold.warnings.length, 0)
  assert.ok(bold.reasons.some(r => /contrast/i.test(r)))

  const hueClash = evaluateLook([
    piece("top", "shirt", "red"),
    piece("pants", "pants", "green"),
    piece("shoes", "shoes", "black")
  ])
  assert.equal(hueClash.verdict, "Possible clash")
  assert.ok(hueClash.score < 55)
  assert.ok(hueClash.warnings.some(w => /red/i.test(w) && /green/i.test(w)))

  const navyBlack = evaluateLook([
    piece("top", "shirt", "navy"),
    piece("pants", "pants", "black")
  ])
  assert.ok(navyBlack.warnings.some(w => /navy/i.test(w) && /black/i.test(w)))

  const solidPattern = evaluateLook([
    { ...piece("top", "shirt", "white"), details: { pattern: "plaid", shape: [0, 0, 0, 0, 0], texture: [0, 0] } },
    { ...piece("pants", "pants", "navy"), details: { pattern: "", shape: [0, 0, 0, 0, 0], texture: [0, 0] } },
    piece("shoes", "shoes", "tan")
  ])
  assert.equal(solidPattern.warnings.length, 0)
  assert.ok(solidPattern.reasons.some(r => /solid \+ pattern/i.test(r)))

  const plaidStripe = evaluateLook([
    { ...piece("top", "shirt", "white"), details: { pattern: "plaid", shape: [0, 0, 0, 0, 0], texture: [0, 0] } },
    { ...piece("pants", "pants", "navy"), details: { pattern: "vertical stripe", shape: [0, 0, 0, 0, 0], texture: [0, 0] } },
    piece("shoes", "shoes", "tan")
  ])
  assert.equal(plaidStripe.verdict, "Possible clash")
  assert.ok(plaidStripe.warnings.some(w => /plaid/i.test(w) && /stripe/i.test(w)))

  const doublePlaid = evaluateLook([
    { ...piece("top", "shirt", "cream"), details: { pattern: "plaid" } },
    { ...piece("pants", "pants", "brown"), details: { pattern: "plaid" } }
  ])
  assert.equal(doublePlaid.verdict, "Possible clash")
  assert.ok(doublePlaid.warnings.some(w => /plaid/i.test(w)))

  const mixedStripes = evaluateLook([
    { ...piece("top", "shirt", "white"), details: { pattern: "horizontal stripe" } },
    { ...piece("pants", "pants", "navy"), details: { pattern: "vertical stripe" } }
  ])
  assert.equal(mixedStripes.verdict, "Possible clash")
  assert.ok(mixedStripes.warnings.some(w => /stripe/i.test(w)))

  const doubleStripes = evaluateLook([
    { ...piece("top", "shirt", "white"), details: { pattern: "vertical stripe" } },
    { ...piece("pants", "pants", "navy"), details: { pattern: "vertical stripe" } }
  ])
  assert.equal(doubleStripes.verdict, "Possible clash")
  assert.ok(doubleStripes.warnings.some(w => /stripe/i.test(w)))

  const plaidPatterned = evaluateLook([
    { ...piece("top", "shirt", "white"), details: { pattern: "plaid" } },
    { ...piece("pants", "pants", "navy"), details: { pattern: "patterned" } }
  ])
  assert.equal(plaidPatterned.verdict, "Possible clash")
  assert.ok(plaidPatterned.warnings.some(w => /plaid/i.test(w)))
})

test("looks supports includeLayer, includeHat, lockedIds, limit > 3, season and occasion", () => {
  const richCloset = [
    { ...piece("tee", "t-shirt", "white"), name: "Cotton Tee" },
    { ...piece("oxford", "shirt", "white"), name: "Tailored Oxford Shirt" },
    { ...piece("sweater", "longsleeve", "navy"), name: "Wool Knit Sweater" },
    { ...piece("shorts", "shorts", "tan"), name: "Linen Shorts" },
    { ...piece("chinos", "pants", "navy"), name: "Tailored Chinos" },
    { ...piece("jeans", "pants", "blue"), name: "Denim Jeans" },
    { ...piece("sneakers", "shoes", "white"), name: "Canvas Sneakers" },
    { ...piece("loafers", "shoes", "brown"), name: "Leather Loafers" },
    { ...piece("jacket", "outwear", "olive"), name: "Field Jacket" },
    { ...piece("cap", "hat", "navy"), name: "Baseball Cap" },
    { ...piece("badJacket", "outwear", "red"), name: "Bright Red Coat" }
  ]

  // Rich metadata on every returned look
  const defaults = looks(richCloset, "tee")
  assert.equal(defaults.length, 3)
  for (const look of defaults) {
    assert.equal(typeof look.score, "number")
    assert.ok(["Strong match", "Balanced", "Bold contrast", "Possible clash"].includes(look.verdict))
    assert.ok(Array.isArray(look.warnings))
    assert.equal(typeof look.reason, "string")
  }

  // limit > 3
  const many = looks(richCloset, "tee", false, { limit: 6 })
  assert.equal(many.length, 6)
  for (let i = 1; i < many.length; i++) {
    assert.ok(many[i - 1].score >= many[i].score)
  }

  // includeLayer & includeHat
  const layered = looks(richCloset, "tee", false, { includeLayer: true, includeHat: true, limit: 4 })
  assert.ok(layered.length > 0)
  assert.ok(layered.some(look => look.ids.includes("jacket")))
  assert.ok(layered.some(look => look.ids.includes("cap")))
  assert.ok(layered.every(look => !look.ids.includes("badJacket") || look.warnings.length === 0))

  // lockedIds keeps the locked piece in every returned look
  const locked = looks(richCloset, "tee", false, { lockedIds: ["shorts", "loafers"] })
  assert.ok(locked.length > 0)
  assert.ok(locked.every(look => look.ids.includes("tee") && look.ids.includes("shorts") && look.ids.includes("loafers")))

  // lockedIds with conflicting slot returns empty
  assert.deepEqual(looks(richCloset, "tee", false, { lockedIds: ["oxford"] }), [])
  // lockedIds with missing id returns empty
  assert.deepEqual(looks(richCloset, "tee", false, { lockedIds: ["does-not-exist"] }), [])

  // season preference ranks warm / cool items higher without returning zero
  const warm = looks(richCloset, "tee", false, { season: "warm", limit: 6 })
  assert.ok(warm.length > 0)
  assert.ok(warm[0].ids.includes("shorts"))

  const cool = looks(richCloset, "loafers", false, { season: "cool", limit: 6 })
  assert.ok(cool.length > 0)
  assert.ok(cool[0].ids.includes("sweater") || cool[0].ids.includes("chinos") || cool[0].ids.includes("jeans"))

  // occasion preference ranks formal / casual items higher without returning zero
  const formal = looks(richCloset, "loafers", false, { occasion: "formal", limit: 6 })
  assert.ok(formal.length > 0)
  assert.ok(formal[0].ids.includes("oxford"))

  const casual = looks(richCloset, "sneakers", false, { occasion: "casual", limit: 6 })
  assert.ok(casual.length > 0)
  assert.ok(casual[0].ids.includes("tee") || casual[0].ids.includes("shorts") || casual[0].ids.includes("jeans"))

  // Keywords absent still return results cleanly
  const plainCloset = [
    piece("a", "shirt", "white"),
    piece("b", "pants", "navy"),
    piece("c", "shoes", "brown")
  ]
  assert.equal(looks(plainCloset, "a", false, { season: "warm", occasion: "formal" }).length, 1)
})

test("similar penalizes extreme pattern mismatches when both items have details.pattern", () => {
  const base = { category: "shirt", color: "white" }
  const items = [
    { id: "anchor", ...base, details: { pattern: "plaid", shape: [0.5, 0.5, 0.5, 0.5, 0.5], texture: [0.2, 0.2] } },
    { id: "samePattern", ...base, details: { pattern: "plaid", shape: [0.5, 0.5, 0.5, 0.5, 0.5], texture: [0.2, 0.2] } },
    { id: "solid", ...base, details: { pattern: "", shape: [0.5, 0.5, 0.5, 0.5, 0.5], texture: [0.2, 0.2] } },
    { id: "stripe", ...base, details: { pattern: "vertical stripe", shape: [0.5, 0.5, 0.5, 0.5, 0.5], texture: [0.2, 0.2] } }
  ]
  assert.deepEqual(similar(items, "anchor"), ["samePattern", "solid", "stripe"])
})
