// Keep the full uncropped alpha channel for subsequent brush edits.
;(() => {
  const image = async src => {
    const img = new Image()
    img.src = src
    await img.decode()
    return img
  }
  const bounds = ({ data, width, height }) => {
    let left = width, right = -1, top = height, bottom = -1
    for (let i = 3; i < data.length; i += 4) {
      if (data[i] < 64) continue
      const x = (i >> 2) % width, y = Math.floor((i >> 2) / width)
      left = Math.min(left, x); right = Math.max(right, x)
      top = Math.min(top, y); bottom = Math.max(bottom, y)
    }
    return right < 0 ? null : [left, top, right - left + 1, bottom - top + 1]
  }

  function parseHex(hex) {
    if (typeof hex !== "string") return null
    const clean = hex.trim().toLowerCase()
    let expanded = null
    if (/^#[0-9a-f]{6}$/.test(clean)) expanded = clean.slice(1)
    else if (/^#[0-9a-f]{3}$/.test(clean)) expanded = clean.slice(1).replace(/[0-9a-f]/g, ch => ch + ch)
    if (!expanded) return null
    return [
      parseInt(expanded.slice(0, 2), 16),
      parseInt(expanded.slice(2, 4), 16),
      parseInt(expanded.slice(4, 6), 16)
    ]
  }

  function rgbToHsl(r, g, b) {
    const rn = r / 255, gn = g / 255, bn = b / 255
    const max = Math.max(rn, gn, bn), min = Math.min(rn, gn, bn)
    const l = (max + min) * 0.5
    const d = max - min
    if (d === 0) return [0, 0, l]
    const s = l > 0.5 ? d / (2 - max - min) : d / (max + min)
    let h
    if (max === rn) h = ((gn - bn) / d + (gn < bn ? 6 : 0))
    else if (max === gn) h = (bn - rn) / d + 2
    else h = (rn - gn) / d + 4
    return [h * 60, s, l]
  }

  function hueToRgb(p, q, t) {
    let u = t
    if (u < 0) u += 1
    if (u > 1) u -= 1
    if (u < 1 / 6) return p + (q - p) * 6 * u
    if (u < 1 / 2) return q
    if (u < 2 / 3) return p + (q - p) * (2 / 3 - u) * 6
    return p
  }

  function hslToRgb(h, s, l) {
    if (s <= 0) {
      const v = Math.max(0, Math.min(255, Math.round(l * 255)))
      return [v, v, v]
    }
    const q = l < 0.5 ? l * (1 + s) : l + s - l * s
    const p = 2 * l - q
    const hk = ((h % 360) + 360) % 360 / 360
    return [
      Math.max(0, Math.min(255, Math.round(hueToRgb(p, q, hk + 1 / 3) * 255))),
      Math.max(0, Math.min(255, Math.round(hueToRgb(p, q, hk) * 255))),
      Math.max(0, Math.min(255, Math.round(hueToRgb(p, q, hk - 1 / 3) * 255)))
    ]
  }

  function percentileFromHistogram(hist, total, frac) {
    const target = Math.max(0, Math.min(total - 1, Math.floor((total - 1) * frac)))
    let acc = 0
    for (let i = 0; i < 256; i++) {
      acc += hist[i]
      if (acc > target) return i / 255
    }
    return 1
  }

  /**
   * Recolor opaque/semi-transparent garment pixels while preserving folds,
   * seams, highlights, and alpha using HSL hue/saturation anchoring and a
   * soft perceptual luminance tone-mapping curve.
   *
   * @param {{ data: Uint8ClampedArray | Uint8Array | number[], width?: number, height?: number }} pixels
   * @param {string} pieceColorHex
   * @param {string} targetColorHex
   */
  function recolorPixels(pixels, pieceColorHex, targetColorHex) {
    if (!pixels || !pixels.data || pixels.data.length < 4) return pixels
    const srcRgb = parseHex(pieceColorHex)
    const dstRgb = parseHex(targetColorHex)
    if (!dstRgb) return pixels
    if (srcRgb && srcRgb[0] === dstRgb[0] && srcRgb[1] === dstRgb[1] && srcRgb[2] === dstRgb[2]) {
      return pixels
    }

    const a = pixels.data
    const hist = new Uint32Array(256)
    let n = 0
    let lumSum = 0

    for (let i = 0; i < a.length; i += 4) {
      if (a[i + 3] <= 63) continue
      const yByte = Math.max(0, Math.min(255, Math.round(0.2126 * a[i] + 0.7152 * a[i + 1] + 0.0722 * a[i + 2])))
      hist[yByte]++
      lumSum += yByte / 255
      n++
    }
    if (n === 0) return pixels

    const p05 = percentileFromHistogram(hist, n, 0.05)
    const med = percentileFromHistogram(hist, n, 0.5)
    const p95 = percentileFromHistogram(hist, n, 0.95)
    const span = Math.max(0, p95 - p05)
    // Fall back to mean if histogram median collides with a hard edge on tiny patches.
    const anchor = span < 0.004 ? lumSum / n : med

    const [tH, tS, tL] = rgbToHsl(dstRgb[0], dstRgb[1], dstRgb[2])

    // Slightly seat ultra-bright targets below 1.0 when the garment has real folds
    // so specular highlights remain distinct from midtones without flat clipping.
    const baseL = tL > 0.90 && span > 0.04 ? tL - (tL - 0.90) * 0.65 : tL

    // Guard denominator so flat or nearly flat garments don't amplify sensor noise.
    const downRange = Math.max(0.08, anchor - p05)
    const upRange = Math.max(0.08, p95 - anchor)

    // Asymmetric soft headroom preserves fold detail on both white->black and black->white.
    const downRoom = Math.max(0.015, Math.min(baseL - 0.025, 0.30 * Math.pow(Math.max(0, baseL), 0.7)))
    const upRoom = Math.max(0.015, Math.min(0.992 - baseL, 0.10 + 0.17 * Math.sqrt(Math.max(0, baseL))))

    const isNeutralTarget = tS < 0.04

    for (let i = 0; i < a.length; i += 4) {
      if (a[i + 3] === 0) continue
      const y = (0.2126 * a[i] + 0.7152 * a[i + 1] + 0.0722 * a[i + 2]) / 255
      const delta = y - anchor
      const norm = delta < 0 ? delta / downRange : delta / upRange
      // Soft S-curve compresses extreme highlights/creases without hard clipping.
      const shade = Math.tanh(norm * 1.1)

      const rawL = shade < 0 ? baseL + shade * downRoom : baseL + shade * upRoom
      const newL = Math.max(0.01, Math.min(0.995, rawL))

      // Gently reduce chroma on specular highlights; keep neutral targets clean.
      const newS = isNeutralTarget
        ? tS
        : shade > 0
          ? Math.max(0, Math.min(1, tS * (1 - 0.22 * shade)))
          : Math.max(0, Math.min(1, tS * (1 + 0.08 * Math.abs(shade))))

      const [r, g, b] = hslToRgb(tH, newS, newL)
      a[i] = r
      a[i + 1] = g
      a[i + 2] = b
    }

    return pixels
  }

  async function automatic(photo, ctx) {
    const jpeg = Uint8Array.from(atob(photo.split(",")[1]), ch => ch.charCodeAt(0))
    const response = await fetch("/mask", { method: "POST", body: jpeg, headers: { "Content-Type": "image/jpeg" }, signal: AbortSignal.timeout(12000) })
    if (!response.ok) throw Error("Mask failed")
    const mask = await createImageBitmap(await response.blob())
    const { width: w, height: h } = ctx.canvas
    ctx.drawImage(mask, 0, 0, w, h)
    mask.close()
    const alpha = ctx.getImageData(0, 0, w, h)
    for (let i = 0; i < alpha.data.length; i += 4) alpha.data[i + 3] = alpha.data[i]
    ctx.putImageData(alpha, 0, 0)
  }

  async function edit(host, item, save) {
    save.disabled = true
    host.innerHTML = '<canvas aria-label="Garment cutout"></canvas><small role="status">Removing the background locally…</small>' +
      '<div class="brush" hidden><button type="button">Erase</button><button type="button">Restore</button>' +
      '<button type="button">Undo</button><button type="button">Reset</button></div>' +
      '<label class="strokeWidth">Brush size <input type="range" min="3" max="46" value="14"></label>'
    const canvas = host.querySelector("canvas"), ctx = canvas.getContext("2d", { willReadFrequently: true })
    const status = host.querySelector("small"), controls = host.querySelector(".brush")
    const [erase, restore, undo, reset] = controls.querySelectorAll("button")
    let source
    try { source = await image(item.photo) } catch { status.textContent = "Photo unavailable."; save.disabled = false; return }
    canvas.width = source.width; canvas.height = source.height
    const w = canvas.width, h = canvas.height
    let fallback = false
    try {
      if (item.cutout) ctx.drawImage(await image(item.cutout), 0, 0, w, h)
      else await automatic(item.photo, ctx)
    } catch { fallback = true; ctx.drawImage(source, 0, 0) }
    const tint = () => {
      ctx.globalCompositeOperation = "source-in"
      ctx.drawImage(source, 0, 0)
      ctx.globalCompositeOperation = "source-over"
    }
    tint()
    const snap = () => ctx.getImageData(0, 0, w, h)
    const initial = snap(), history = []
    function check() {
      const ok = !!bounds(snap())
      status.textContent = !ok ? "Restore part of the garment to save." : fallback ? "Automatic removal unavailable. Erase the background manually." : "Drag on the photo to touch up the edges."
      save.disabled = !ok
      undo.disabled = !history.length
    }
    function remember() { history.push(snap()); if (history.length > 8) history.shift() }
    let tool = "erase", last
    function select(mode) {
      tool = mode
      erase.setAttribute("aria-pressed", String(mode === "erase"))
      restore.setAttribute("aria-pressed", String(mode === "restore"))
    }
    erase.onclick = () => select("erase")
    restore.onclick = () => select("restore")
    undo.onclick = () => { if (history.length) ctx.putImageData(history.pop(), 0, 0); check() }
    reset.onclick = () => { remember(); ctx.putImageData(initial, 0, 0); check() }
    function stroke(event) {
      const rect = canvas.getBoundingClientRect()
      const x = (event.clientX - rect.left) * w / rect.width, y = (event.clientY - rect.top) * h / rect.height
      ctx.globalCompositeOperation = tool === "erase" ? "destination-out" : "source-over"
      ctx.lineWidth = host.querySelector("input").valueAsNumber * w / rect.width; ctx.lineCap = "round"
      ctx.beginPath(); ctx.moveTo(...(last || [x + .01, y])); ctx.lineTo(x, y); ctx.stroke()
      ctx.globalCompositeOperation = "source-over"
      if (tool === "restore") tint()
      last = [x, y]
    }
    canvas.onpointerdown = e => {
      if (!e.isPrimary) return
      remember(); canvas.setPointerCapture(e.pointerId); stroke(e)
    }
    canvas.onpointermove = e => { if (last && canvas.hasPointerCapture(e.pointerId)) stroke(e) }
    canvas.onlostpointercapture = () => { last = null; check() }
    controls.hidden = false
    select("erase"); check()
    return () => save.disabled ? null : canvas.toDataURL("image/png")
  }

  // Render at the visible garment bounds. Only tint copies for a color preview.
  async function paint(canvas, piece, color) {
    const src = await image(piece.cutout)
    canvas.width = src.width; canvas.height = src.height
    const ctx = canvas.getContext("2d", { willReadFrequently: true })
    ctx.drawImage(src, 0, 0)
    const pixels = ctx.getImageData(0, 0, src.width, src.height), box = bounds(pixels)
    if (!box) return
    if (color !== piece.color) {
      recolorPixels(pixels, globalThis.pieceColors[piece.color], globalThis.pieceColors[color])
    }
    canvas.width = box[2]; canvas.height = box[3]
    ctx.putImageData(pixels, -box[0], -box[1])
  }

  const api = { edit, paint, automatic, bounds, recolorPixels }
  if (typeof window !== "undefined") window.Cutout = api
  globalThis.Cutout = api
  if (typeof module !== "undefined" && module.exports) module.exports = api
})()
