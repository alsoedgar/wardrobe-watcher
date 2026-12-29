(function () {
  "use strict"

  const slots = new Map([
    ["outwear", "layer"], ["hat", "hat"], ["shoes", "shoes"], ["dress", "dress"],
    ["shirt", "top"], ["t-shirt", "top"], ["longsleeve", "top"],
    ["pants", "bottom"], ["shorts", "bottom"], ["skirt", "bottom"]
  ])
  const slot = category => slots.get(category)

  const defaultColors = Object.freeze({
    black: "#292928", charcoal: "#4c4c4d", gray: "#94938f", white: "#faf9f4",
    cream: "#eadfc9", tan: "#bd9a6e", brown: "#79523e", olive: "#70704c",
    green: "#3f7457", teal: "#368785", navy: "#343f56", blue: "#5579a4",
    "light blue": "#adcadf", burgundy: "#7d3444", red: "#b44236", pink: "#da9f9e",
    purple: "#8d72a3", orange: "#d48143", yellow: "#debd57"
  })

  const families = [
    ["black", "charcoal", "gray"], ["white", "cream"], ["tan", "brown"],
    ["olive", "green", "teal"], ["navy", "blue", "light blue"],
    ["burgundy", "red", "pink"], ["purple"], ["orange", "yellow"]
  ]
  const family = new Map(families.flatMap(group => group.map(color => [color, group])))
  const neutral = new Set(["black", "charcoal", "gray", "white", "cream", "tan", "brown", "navy"])

  const normalize = value => typeof value === "string" ? value.trim().toLowerCase() : ""
  const related = (a, b) => {
    const ka = normalize(a), kb = normalize(b)
    return family.has(ka) && family.get(ka) === family.get(kb)
  }

  function colorHex(color) {
    const key = normalize(color)
    const palette = globalThis.pieceColors
    if (palette && Object.hasOwn(palette, key)) return palette[key]
    if (Object.hasOwn(defaultColors, key)) return defaultColors[key]
    if (/^#[a-f\d]{6}$/.test(key)) return key
    if (/^#[a-f\d]{3}$/.test(key)) return "#" + key.slice(1).replace(/[a-f\d]/g, ch => ch + ch)
    return null
  }

  function hexToHsl(hex) {
    const r = parseInt(hex.slice(1, 3), 16) / 255
    const g = parseInt(hex.slice(3, 5), 16) / 255
    const b = parseInt(hex.slice(5, 7), 16) / 255
    const max = Math.max(r, g, b), min = Math.min(r, g, b)
    const delta = max - min
    const l = (max + min) / 2
    let h = 0, s = 0
    if (delta > 0) {
      s = delta / (1 - Math.abs(2 * l - 1))
      if (max === r) h = ((g - b) / delta) % 6
      else if (max === g) h = (b - r) / delta + 2
      else h = (r - g) / delta + 4
      h = (h * 60 + 360) % 360
    }
    return { h, s, l }
  }

  function colorInfo(color) {
    const name = normalize(color)
    const hex = colorHex(name)
    const { h, s, l } = hex ? hexToHsl(hex) : { h: 0, s: 0, l: 0.5 }
    const isNeutral = neutral.has(name)
      || s < 0.16
      || l >= 0.90
      || l <= 0.18
      || (l >= 0.82 && s <= 0.45 && h >= 25 && h <= 65)
    return { name, hex, h, s, l, isNeutral }
  }

  function hueDiff(h1, h2) {
    const diff = Math.abs(h1 - h2) % 360
    return diff > 180 ? 360 - diff : diff
  }

  const inRange = (h, low, high) => low <= high ? h >= low && h <= high : h >= low || h <= high
  const pairMatches = (a, b, testA, testB) => (testA(a) && testB(b)) || (testA(b) && testB(a))

  const isRedHue = c => inRange(c.h, 345, 18) && c.s >= 0.40 && c.l >= 0.30 && c.l <= 0.62
  const isGreenHue = c => inRange(c.h, 115, 165) && c.s >= 0.25 && c.l >= 0.22 && c.l <= 0.68
  const isOrangeHue = c => inRange(c.h, 18, 42) && c.s >= 0.40 && c.l >= 0.35 && c.l <= 0.72
  const isPurpleHue = c => inRange(c.h, 255, 300) && c.s >= 0.18 && c.l >= 0.25 && c.l <= 0.75
  const isTealHue = c => inRange(c.h, 165, 195) && c.s >= 0.30 && c.l >= 0.20 && c.l <= 0.62
  const isBurgundyHue = c => inRange(c.h, 330, 10) && c.s >= 0.30 && c.l <= 0.42
  const isPinkHue = c => inRange(c.h, 330, 18) && c.s >= 0.30 && c.l >= 0.65

  function colorHarmony(a, b) {
    const ca = colorInfo(a)
    const cb = colorInfo(b)
    const ka = ca.name, kb = cb.name
    const dL = Math.abs(ca.l - cb.l)

    if (ka && ka === kb) {
      return { score: 78, label: "Monochrome", warning: null }
    }

    if (ca.isNeutral && cb.isNeutral) {
      const isNavyBlack = (ka === "navy" && kb === "black") || (ka === "black" && kb === "navy")
      if (isNavyBlack || (ca.l <= 0.30 && cb.l <= 0.30 && dL <= 0.14 && hueDiff(ca.h, cb.h) >= 90)) {
        return {
          score: 72,
          label: "Low contrast",
          warning: `${ka} and ${kb} are both very dark with low contrast; add a lighter piece for separation.`
        }
      }
      if (related(ka, kb)) {
        return { score: 90, label: "Tonal neutrals", warning: null }
      }
      return { score: dL >= 0.40 ? 92 : 86, label: "Neutral pairing", warning: null }
    }

    if (ca.isNeutral || cb.isNeutral) {
      return { score: dL >= 0.20 ? 92 : 88, label: "Neutral anchor", warning: null }
    }

    const key = [ka, kb].sort().join("+")
    const dH = hueDiff(ca.h, cb.h)

    if (key === "green+red" || pairMatches(ca, cb, isRedHue, isGreenHue)) {
      return {
        score: 34,
        label: "Clashing",
        warning: `${ka} and ${kb} clash strongly unless muted or worn intentionally.`
      }
    }
    if (key === "orange+purple" || pairMatches(ca, cb, isOrangeHue, isPurpleHue)) {
      return {
        score: 36,
        label: "Clashing",
        warning: `${ka} and ${kb} create a harsh contrast that can clash.`
      }
    }
    if (key === "burgundy+teal" || pairMatches(ca, cb, isTealHue, isBurgundyHue)) {
      return {
        score: 42,
        label: "Clashing",
        warning: `${ka} and ${kb} compete closely in intensity and can clash.`
      }
    }
    if (key === "orange+pink" || pairMatches(ca, cb, isPinkHue, isOrangeHue)) {
      return {
        score: 44,
        label: "Tension",
        warning: `${ka} and ${kb} create color tension; ground them with a neutral.`
      }
    }
    if (key === "pink+red" || pairMatches(ca, cb, isPinkHue, isRedHue)) {
      return {
        score: 58,
        label: "Tension",
        warning: `${ka} and ${kb} create slight tonal tension; separate them with a neutral.`
      }
    }

    if (related(ka, kb)) {
      if (dH >= 10 && dH <= 40 && dL < 0.08 && Math.min(ca.s, cb.s) >= 0.28) {
        return {
          score: 66,
          label: "Close tones",
          warning: `${ka} and ${kb} are very close in hue and depth; adding lightness contrast helps.`
        }
      }
      return { score: dL >= 0.15 ? 92 : 86, label: "Tonal", warning: null }
    }

    if (dH >= 150) {
      return { score: 78, label: "Bold contrast", warning: null }
    }

    if (dH >= 8 && dH <= 35 && dL < 0.16 && Math.min(ca.s, cb.s) >= 0.25) {
      return {
        score: 48,
        label: "Close tones",
        warning: `${ka} and ${kb} sit too close on the color wheel and can look mismatched.`
      }
    }

    if (dH <= 45) {
      return { score: 82, label: "Analogous", warning: null }
    }

    if (dH >= 115) {
      return { score: 62, label: "Bold contrast", warning: null }
    }

    if (Math.min(ca.s, cb.s) < 0.25) {
      return { score: 52, label: "Bold contrast", warning: null }
    }

    return {
      score: 48,
      label: "Tension",
      warning: `${ka} and ${kb} are an unconventional pairing; a neutral piece helps balance them.`
    }
  }

  const patternOf = piece => normalize(piece?.details?.pattern)
  const isSolidPattern = p => !p || p === "solid" || p === "plain"
  const isStripePattern = p => p.includes("stripe")
  const isPlaidPattern = p => p.includes("plaid") || p.includes("check") || p.includes("tartan")

  function patternClash(pa, pb) {
    if (isSolidPattern(pa) || isSolidPattern(pb)) return null
    const aPlaid = isPlaidPattern(pa), bPlaid = isPlaidPattern(pb)
    const aStripe = isStripePattern(pa), bStripe = isStripePattern(pb)

    if (aPlaid && bPlaid) {
      return { penalty: 28, severe: true, warning: "Competing plaid patterns look busy; pair one with a solid piece." }
    }
    if ((aPlaid && bStripe) || (bPlaid && aStripe)) {
      const stripe = aStripe ? pa : pb
      return { penalty: 26, severe: true, warning: `Plaid and ${stripe} compete visually; swap one for a solid piece.` }
    }
    if (aPlaid || bPlaid) {
      return { penalty: 22, severe: true, warning: "Plaid and another strong pattern compete visually." }
    }
    if (aStripe && bStripe) {
      if (pa !== pb) {
        return { penalty: 22, severe: true, warning: `Mixing ${pa} and ${pb} can look busy; keep to one stripe.` }
      }
      return { penalty: 22, severe: true, warning: `Double ${pa} patterns compete visually; ground one with a solid piece.` }
    }
    return { penalty: 18, severe: false, warning: "Multiple strong patterns compete visually; pair one with a solid piece." }
  }

  function evaluateLook(pieces) {
    if (!Array.isArray(pieces) || pieces.length === 0) {
      return { score: 0, verdict: "Possible clash", reasons: [], warnings: ["Add at least two pieces to evaluate a look."] }
    }
    if (pieces.length === 1) {
      return { score: 75, verdict: "Balanced", reasons: ["Single piece ready to build around."], warnings: [] }
    }

    const reasons = []
    const warnings = []
    const addUnique = (list, text) => {
      if (text && !list.includes(text)) list.push(text)
    }

    const colors = pieces.map(item => normalize(item.color))
    const infos = pieces.map(item => colorInfo(item.color))
    let sumScore = 0
    let minScore = 100
    let pairCount = 0
    let hardColorClashes = 0
    let boldPair = null
    let tonalPair = null
    let analogousPair = null

    for (let i = 0; i < pieces.length; i++) {
      for (let j = i + 1; j < pieces.length; j++) {
        const harmony = colorHarmony(pieces[i].color, pieces[j].color)
        sumScore += harmony.score
        if (harmony.score < minScore) minScore = harmony.score
        pairCount++

        if (harmony.warning) {
          addUnique(warnings, harmony.warning)
          if (harmony.score <= 44) hardColorClashes++
        } else if (harmony.label === "Bold contrast" && !boldPair) {
          boldPair = [colors[i], colors[j]]
        } else if (harmony.label === "Tonal" && !tonalPair) {
          tonalPair = [colors[i], colors[j]]
        } else if (harmony.label === "Analogous" && !analogousPair) {
          analogousPair = [colors[i], colors[j]]
        }
      }
    }

    let patternPenalty = 0
    let severePatternClash = false
    let strongPatterns = 0
    let solidPieces = 0

    for (let i = 0; i < pieces.length; i++) {
      const pi = patternOf(pieces[i])
      if (isSolidPattern(pi)) solidPieces++
      else strongPatterns++
      for (let j = i + 1; j < pieces.length; j++) {
        const clash = patternClash(pi, patternOf(pieces[j]))
        if (clash) {
          patternPenalty += clash.penalty
          if (clash.severe) severePatternClash = true
          addUnique(warnings, clash.warning)
        }
      }
    }

    const repeated = colors.find((color, i) => color && colors.indexOf(color) !== i)
    const accents = colors.filter((color, i) => color && !infos[i].isNeutral)
    const uniqueAccents = [...new Set(accents)]
    const allAccentsRelated = uniqueAccents.every(color => related(uniqueAccents[0], color))
    const allRelated = colors.every(color => color && related(colors[0], color))
    const hasNeutral = infos.some(info => info.isNeutral)

    if (accents.length === 0) {
      addUnique(reasons, "A neutral base keeps the look understated.")
    } else if (uniqueAccents.length === 1 && hasNeutral) {
      addUnique(reasons, `A neutral base lets ${uniqueAccents[0]} stand out.`)
    }
    if (repeated) {
      addUnique(reasons, `Repeating ${repeated} ties the pieces together.`)
    }
    if (allRelated && new Set(colors).size > 1) {
      addUnique(reasons, `Tonal shades of ${colors[0]} and ${colors[1]} create a cohesive look.`)
    } else if (tonalPair) {
      addUnique(reasons, `Tonal harmony between ${tonalPair[0]} and ${tonalPair[1]}.`)
    }
    if (analogousPair) {
      addUnique(reasons, `Analogous harmony between ${analogousPair[0]} and ${analogousPair[1]}.`)
    }
    if (boldPair && hardColorClashes === 0) {
      addUnique(reasons, `Balanced contrast between ${boldPair[0]} and ${boldPair[1]}.`)
    } else if (uniqueAccents.length >= 2 && !allAccentsRelated && hardColorClashes === 0 && !warnings.length) {
      addUnique(reasons, `Pair ${uniqueAccents[0]} with ${uniqueAccents[1]} for a bolder palette.`)
    }
    if (strongPatterns === 1 && solidPieces >= 1) {
      addUnique(reasons, "Clean solid + pattern pairing keeps the look focused.")
    }

    const avgColor = pairCount ? sumScore / pairCount : 75
    let score = 0.65 * avgColor + 0.35 * minScore - patternPenalty
    if (hardColorClashes > 0) score -= 10 * hardColorClashes
    if (severePatternClash) score = Math.min(score, 54)
    if (hardColorClashes > 0) score = Math.min(score, 52)
    score = Math.max(0, Math.min(100, Math.round(score)))

    let verdict
    if (score < 55 || severePatternClash || hardColorClashes > 0) {
      verdict = "Possible clash"
    } else if (boldPair || (uniqueAccents.length >= 2 && !allAccentsRelated)) {
      verdict = "Bold contrast"
    } else if (score >= 85 && warnings.length === 0) {
      verdict = "Strong match"
    } else {
      verdict = "Balanced"
    }

    return { score, verdict, reasons, warnings }
  }

  function explain(pieces) {
    return evaluateLook(pieces).reasons[0] || "Balanced combination of pieces."
  }

  const warmNameRe = /\b(tank|camisole|sleeveless|short[\s-]?sleeve|linen|sandal|flip|espadrille|sundress|tee|t-shirt|shorts?|polo|crop|summer|lightweight)\b/
  const coolNameRe = /\b(coat|jacket|blazer|parka|puffer|trench|cardigan|sweater|knit|hoodie|fleece|wool|flannel|turtleneck|sweatshirt|boots?|beanie|scarf|thermal|long[\s-]?sleeve|winter|fall|autumn|heavy)\b/
  const casualNameRe = /\b(tee|t-shirt|jeans?|denim|sneakers?|trainers?|hoodie|sweatshirt|joggers?|sweats?|cargo|cap|beanie|sandals?|shorts?|graphic|casual|flannel|tunic)\b/
  const smartNameRe = /\b(oxford|button|blazer|chinos?|trousers?|loafers?|chelsea|boots?|midi|pleated|polo|knit|sweater|cardigan|trench|coat|blouse|dress|skirt|smart|work|office)\b/
  const formalNameRe = /\b(suit|blazer|tux(?:edo)?|gown|evening|dress[\s-]?shoes?|oxford|derby|heels?|pumps?|stiletto|trousers?|slacks?|silk|satin|formal|cocktail|pencil|tailored)\b/

  function seasonFit(piece, season) {
    if (season === "all") return 0
    const cat = normalize(piece.category)
    const name = normalize(piece.name)
    const isWarm = cat === "shorts" || cat === "t-shirt" || cat === "dress" || cat === "skirt" || warmNameRe.test(name)
    const isCool = cat === "outwear" || cat === "longsleeve" || cat === "pants" || coolNameRe.test(name)
    if (season === "warm") return isWarm ? 1 : isCool ? -1 : 0
    if (season === "cool") return isCool ? 1 : isWarm ? -1 : 0
    return 0
  }

  function occasionFit(piece, occasion) {
    if (occasion === "all") return 0
    const cat = normalize(piece.category)
    const name = normalize(piece.name)
    const isCasual = cat === "t-shirt" || cat === "shorts" || cat === "hat" || casualNameRe.test(name)
    const isSmart = cat === "shirt" || cat === "outwear" || cat === "skirt" || cat === "dress" || smartNameRe.test(name)
    const isFormal = cat === "dress" || cat === "shirt" || formalNameRe.test(name)

    if (occasion === "casual") {
      if (/\b(suit|tux(?:edo)?|gown|evening|stiletto|formal|cocktail)\b/.test(name)) return -1
      return isCasual ? 1 : 0
    }
    if (occasion === "smart") {
      if (cat === "shorts" || cat === "hat" || /\b(hoodie|sweat|jogger|graphic|flip|sandal|beanie|cap)\b/.test(name)) return -1
      return isSmart ? 1 : 0
    }
    if (occasion === "formal") {
      if (cat === "shorts" || cat === "t-shirt" || cat === "hat" || /\b(tee|jean|denim|sneaker|trainer|hoodie|sweat|jogger|cargo|cap|beanie|sandal|flip|graphic)\b/.test(name)) return -1
      return isFormal ? 1 : 0
    }
    return 0
  }

  function preferenceBonus(pieces, season, occasion) {
    if (!pieces.length) return 0
    const s = season === "all" ? 0 : pieces.reduce((sum, p) => sum + seasonFit(p, season), 0) / pieces.length
    const o = occasion === "all" ? 0 : pieces.reduce((sum, p) => sum + occasionFit(p, occasion), 0) / pieces.length
    return (s + o) * 12
  }

  function looks(items, anchorId, allowWish = false, options) {
    const anchor = items.find(item => item.id === anchorId)
    const fixed = slot(anchor?.category)
    if (!fixed) return []

    const hasOptions = options !== undefined && options !== null
    const opts = hasOptions ? options : {}
    const limit = opts.limit ?? (hasOptions ? 6 : 3)
    if (limit <= 0) return []

    const includeLayer = Boolean(opts.includeLayer)
    const includeHat = Boolean(opts.includeHat)
    const season = normalize(opts.season) || "all"
    const occasion = normalize(opts.occasion) || "all"
    const lockedIds = Array.isArray(opts.lockedIds) ? [...new Set(opts.lockedIds)] : []

    const fixedPieces = [anchor]
    const fixedSlots = new Set([fixed])
    for (const id of lockedIds) {
      if (id === anchorId) continue
      const piece = items.find(item => item.id === id)
      const pieceSlot = slot(piece?.category)
      if (!piece || !pieceSlot) return []
      if (fixedSlots.has(pieceSlot)) return []
      fixedPieces.push(piece)
      fixedSlots.add(pieceSlot)
    }

    const fixedWishCount = fixedPieces.filter(piece => !piece.owned).length
    if (fixedWishCount > 1) return []
    if (fixedWishCount === 1 && anchor.owned && !allowWish) return []

    const canShop = allowWish && anchor.owned && fixedWishCount === 0
    const outfits = []

    // Shortlist owned and wishlist pieces separately so even a large wishlist
    // cannot crowd out an owned option needed to finish an outfit.
    function shortlist(position) {
      const candidates = items.filter(item =>
        slot(item.category) === position && !fixedPieces.some(p => p.id === item.id)
      )
      const rank = item => {
        const harmony = fixedPieces.reduce((sum, p) => sum + colorHarmony(p.color, item.color).score, 0) / fixedPieces.length
        return harmony + preferenceBonus([item], season, occasion)
      }
      candidates.sort((a, b) => rank(b) - rank(a))
      const owned = candidates.filter(item => item.owned).slice(0, 8)
      return canShop ? owned.concat(candidates.filter(item => !item.owned).slice(0, 4)) : owned
    }

    function maybeAttachOptional(pieces, position, shopping) {
      if (fixedSlots.has(position)) return pieces
      const baseEval = evaluateLook(pieces)
      const candidates = items.filter(item =>
        slot(item.category) === position
        && !pieces.some(p => p.id === item.id)
        && (item.owned || shopping)
      )
      let best = null
      for (const candidate of candidates) {
        const trial = [...pieces, candidate]
        const trialEval = evaluateLook(trial)
        if (trialEval.warnings.length > baseEval.warnings.length) continue
        if (trialEval.score < Math.max(60, Math.min(72, baseEval.score - 4))) continue
        const trialRank = trialEval.score + preferenceBonus(trial, season, occasion)
        if (!best || trialRank > best.rank) {
          best = { pieces: trial, rank: trialRank }
        }
      }
      return best ? best.pieces : pieces
    }

    function complete(pools, pieces, shopping) {
      if (!pools.length) {
        let finalPieces = pieces
        let remainingShop = shopping
        if (includeLayer) {
          const withLayer = maybeAttachOptional(finalPieces, "layer", remainingShop)
          if (withLayer !== finalPieces) {
            if (!withLayer[withLayer.length - 1].owned) remainingShop = false
            finalPieces = withLayer
          }
        }
        if (includeHat) {
          finalPieces = maybeAttachOptional(finalPieces, "hat", remainingShop)
        }
        const evaluation = evaluateLook(finalPieces)
        const rankScore = evaluation.score + preferenceBonus(finalPieces, season, occasion)
        outfits.push({ pieces: finalPieces, evaluation, rankScore })
        return
      }
      const [optionsPool, ...rest] = pools
      for (const item of optionsPool) {
        if (!item.owned && !shopping) continue
        complete(rest, [...pieces, item], shopping && item.owned)
      }
    }

    for (const shape of [["top", "bottom", "shoes"], ["dress", "shoes"]]) {
      const compatible = [...fixedSlots].every(pos => shape.includes(pos) || pos === "layer" || pos === "hat")
      if (!compatible) continue
      const pools = shape.filter(position => !fixedSlots.has(position)).map(shortlist)
      complete(pools, fixedPieces, canShop)
    }

    const includesWish = outfit => outfit.pieces.some(piece => !piece.owned)
    return outfits
      .sort((a, b) => (canShop && Number(includesWish(b)) - Number(includesWish(a))) || b.rankScore - a.rankScore)
      .slice(0, limit)
      .map(({ pieces, evaluation }) => ({
        ids: pieces.map(item => item.id),
        reason: evaluation.reasons[0] || explain(pieces),
        score: evaluation.score,
        verdict: evaluation.verdict,
        warnings: evaluation.warnings
      }))
  }

  function cosine(a, b) {
    if (!a?.length || a.length !== b?.length) return 0
    let dot = 0, aa = 0, bb = 0
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i]
      aa += a[i] ** 2
      bb += b[i] ** 2
    }
    const value = dot / Math.sqrt(aa * bb)
    return Number.isFinite(value) ? value : 0
  }

  function similar(items, anchorId, ignoreColor = false) {
    const anchor = items.find(item => item.id === anchorId)
    const fixed = slot(anchor?.category)
    if (!fixed) return []
    return items.filter(item => item.id !== anchorId && slot(item.category) === fixed)
      .map(item => {
        const category = item.category === anchor.category ? 1 : 0
        const color = item.color === anchor.color ? 1 : related(item.color, anchor.color) ? 0.5 : 0
        const visual = anchor.similarity && item.similarity ? cosine(anchor.similarity, item.similarity) : cosine(anchor.embedding, item.embedding)
        const a = anchor.details, b = item.details
        let detail = 0
        if (a && b) {
          const distance = Array.isArray(a.shape) && Array.isArray(b.shape)
            ? a.shape.reduce((sum, v, i) => sum + Math.abs(v - b.shape[i]), 0) / 5
            : 0
          const textureDiff = Array.isArray(a.texture) && Array.isArray(b.texture)
            ? Math.abs(a.texture[0] - b.texture[0]) + Math.abs(a.texture[1] - b.texture[1])
            : 0
          const pa = patternOf(anchor), pb = patternOf(item)
          let patternScore = 0
          if (pa === pb) patternScore = 0.8
          else if (!isSolidPattern(pa) && !isSolidPattern(pb)) {
            const extreme = (isPlaidPattern(pa) && isStripePattern(pb))
              || (isPlaidPattern(pb) && isStripePattern(pa))
              || (isStripePattern(pa) && isStripePattern(pb) && pa !== pb)
            patternScore = extreme ? -0.6 : -0.35
          } else {
            patternScore = -0.15
          }
          detail = 1 - distance + patternScore - textureDiff
        }
        if (anchor.brand && anchor.brand.toLowerCase() === item.brand?.toLowerCase()) detail += 1
        if (anchor.size && anchor.size.toLowerCase() === item.size?.toLowerCase()) detail += 0.5
        return { id: item.id, category, score: 3 * category + 2 * visual + detail + (ignoreColor ? 0 : color) }
      })
      .sort((a, b) => b.score - a.score || b.category - a.category)
      .slice(0, 4).map(match => match.id)
  }

  globalThis.ClosetEngine = { slot, looks, similar, colorHarmony, evaluateLook }
  if (typeof module !== "undefined") module.exports = globalThis.ClosetEngine
})()
