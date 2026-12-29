const test = require("node:test")
const assert = require("node:assert/strict")
const { recolorPixels } = require("./cutout.js")

const COLORS = {
  black: "#292928",
  white: "#faf9f4",
  cream: "#eadfc9",
  olive: "#70704c",
  navy: "#343f56",
  burgundy: "#7d3444"
}

function makePatch(rgbList, alpha = 255) {
  const data = new Uint8ClampedArray(rgbList.length * 4)
  rgbList.forEach(([r, g, b, a], i) => {
    data[i * 4] = r
    data[i * 4 + 1] = g
    data[i * 4 + 2] = b
    data[i * 4 + 3] = a === undefined ? alpha : a
  })
  return { data, width: rgbList.length, height: 1 }
}

function rgbToHue([r, g, b]) {
  const rn = r / 255, gn = g / 255, bn = b / 255
  const max = Math.max(rn, gn, bn), min = Math.min(rn, gn, bn), d = max - min
  if (d === 0) return 0
  let h
  if (max === rn) h = (gn - bn) / d + (gn < bn ? 6 : 0)
  else if (max === gn) h = (bn - rn) / d + 2
  else h = (rn - gn) / d + 4
  return h * 60
}

function hueDiff(a, b) {
  const d = Math.abs(a - b) % 360
  return d > 180 ? 360 - d : d
}

const lum = (data, i) => 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]

function hexRgb(hex) {
  return hex.slice(1).match(/../g).map(v => parseInt(v, 16))
}

function stats(pixels) {
  const lums = []
  let min = 255, max = 0, sum = 0
  for (let i = 0; i < pixels.data.length; i += 4) {
    if (pixels.data[i + 3] <= 63) continue
    const y = lum(pixels.data, i)
    lums.push(y)
    min = Math.min(min, y)
    max = Math.max(max, y)
    sum += y
    for (let k = 0; k < 3; k++) {
      const v = pixels.data[i + k]
      assert.ok(Number.isFinite(v) && v >= 0 && v <= 255, `RGB out of range: ${v}`)
    }
  }
  return { min, max, range: max - min, mean: sum / lums.length, lums }
}

test("empty cutout and fully transparent inputs are handled safely", () => {
  const empty = { data: new Uint8ClampedArray(0), width: 0, height: 0 }
  assert.equal(recolorPixels(empty, COLORS.white, COLORS.black), empty)

  const faint = makePatch([[200, 100, 50, 0], [180, 90, 40, 40]])
  const before = Array.from(faint.data)
  recolorPixels(faint, COLORS.white, COLORS.navy)
  assert.deepEqual(Array.from(faint.data), before)
})

test("alpha channel is preserved and fully transparent pixels are untouched", () => {
  const pixels = makePatch([
    [12, 34, 56, 0],
    [220, 220, 215, 64],
    [235, 235, 230, 180],
    [250, 250, 245, 255]
  ])
  recolorPixels(pixels, COLORS.white, COLORS.burgundy)
  assert.deepEqual(Array.from(pixels.data.slice(0, 4)), [12, 34, 56, 0])
  assert.equal(pixels.data[7], 64)
  assert.equal(pixels.data[11], 180)
  assert.equal(pixels.data[15], 255)
})

test("white to black preserves shadow/highlight variance without clipping to flat 0", () => {
  const pixels = makePatch([
    [185, 184, 178],
    [215, 214, 208],
    [240, 239, 234],
    [250, 249, 244],
    [254, 254, 252]
  ])
  recolorPixels(pixels, COLORS.white, COLORS.black)
  const s = stats(pixels)
  assert.ok(s.min > 5, `Shadow should stay above flat 0, got ${s.min}`)
  assert.ok(s.max < 110, `Highlight should stay dark enough for black, got ${s.max}`)
  assert.ok(s.range >= 30, `Folds must stay visible, got range ${s.range}`)
  // Monotonic ordering preserved from shadow to highlight.
  for (let i = 1; i < s.lums.length; i++) {
    assert.ok(s.lums[i] >= s.lums[i - 1], `Expected non-decreasing luminance at ${i}`)
  }
})

test("black to white preserves fold variance without clipping to flat 255", () => {
  const pixels = makePatch([
    [18, 18, 17],
    [32, 32, 31],
    [42, 42, 41],
    [58, 58, 56],
    [78, 78, 75]
  ])
  recolorPixels(pixels, COLORS.black, COLORS.white)
  const s = stats(pixels)
  assert.ok(s.mean > 205, `Mean should read as white, got ${s.mean}`)
  assert.ok(s.range >= 35, `Fold contrast should remain visible, got range ${s.range}`)
  assert.ok(s.min < 220, `Fold shadow should be darker than flat white, got ${s.min}`)
  assert.ok(s.max <= 255)
  for (let i = 1; i < s.lums.length; i++) {
    assert.ok(s.lums[i] >= s.lums[i - 1], `Expected non-decreasing luminance at ${i}`)
  }
})

test("olive to navy lands near navy hue and mean luminance", () => {
  const pixels = makePatch([
    [82, 82, 54],
    [98, 98, 66],
    [112, 112, 76],
    [130, 130, 90],
    [148, 148, 104]
  ])
  recolorPixels(pixels, COLORS.olive, COLORS.navy)
  const target = hexRgb(COLORS.navy)
  const targetHue = rgbToHue(target)
  const targetLum = 0.2126 * target[0] + 0.7152 * target[1] + 0.0722 * target[2]
  const s = stats(pixels)
  assert.ok(Math.abs(s.mean - targetLum) < 25, `Mean luminance ${s.mean} should be near ${targetLum}`)

  const mid = [pixels.data[8], pixels.data[9], pixels.data[10]]
  assert.ok(hueDiff(rgbToHue(mid), targetHue) < 8, `Expected hue near ${targetHue}, got ${rgbToHue(mid)}`)
  assert.ok(mid[2] > mid[0], "Navy midtone should be bluer than red")
  assert.ok(s.range >= 25, `Expected visible shading variance, got ${s.range}`)
})

test("cream to burgundy preserves hue and shading on chromatic dark targets", () => {
  const pixels = makePatch([
    [186, 174, 152],
    [214, 203, 182],
    [234, 223, 201],
    [245, 236, 218]
  ])
  recolorPixels(pixels, COLORS.cream, COLORS.burgundy)
  const targetHue = rgbToHue(hexRgb(COLORS.burgundy))
  const mid = [pixels.data[8], pixels.data[9], pixels.data[10]]
  assert.ok(hueDiff(rgbToHue(mid), targetHue) < 8)
  const s = stats(pixels)
  assert.ok(s.range >= 25)
  assert.ok(s.min > 8)
})

test("same-color recolor is a no-op and flat uniform patches match target color", () => {
  const same = makePatch([[100, 110, 120]])
  recolorPixels(same, COLORS.navy, COLORS.navy)
  assert.deepEqual(Array.from(same.data), [100, 110, 120, 255])

  const flat = makePatch([[120, 120, 120], [120, 120, 120], [120, 120, 120]])
  recolorPixels(flat, COLORS.olive, COLORS.navy)
  const target = hexRgb(COLORS.navy)
  for (let k = 0; k < 3; k++) {
    assert.ok(Math.abs(flat.data[k] - target[k]) <= 2, `Channel ${k}: got ${flat.data[k]} vs ${target[k]}`)
  }
})
