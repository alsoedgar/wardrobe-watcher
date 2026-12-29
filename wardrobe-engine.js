(function () {
  "use strict"

  const slots = new Map([
    ["outwear", "layer"], ["hat", "hat"], ["shoes", "shoes"], ["dress", "dress"],
    ["shirt", "top"], ["t-shirt", "top"], ["longsleeve", "top"],
    ["pants", "bottom"], ["shorts", "bottom"], ["skirt", "bottom"]
  ])
  const slot = category => slots.get(category)

  const families = [
    ["black", "charcoal", "gray"], ["white", "cream"], ["tan", "brown"],
    ["olive", "green", "teal"], ["navy", "blue", "light blue"],
    ["burgundy", "red", "pink"], ["purple"], ["orange", "yellow"]
  ]
  const family = new Map(families.flatMap(group => group.map(color => [color, group])))
  const related = (a, b) => family.has(a) && family.get(a) === family.get(b)
  const neutral = new Set(["black", "charcoal", "gray", "white", "cream", "tan", "brown", "navy"])

  // Coordinate different pieces with neutrals or tones from the same family.
  // A small bonus for contrast keeps an identical color from always winning.
  function pairing(a, b) {
    if (a === b) return 3
    if (related(a, b)) return 4
    if (neutral.has(a) || neutral.has(b)) return 4
    return 1
  }

  function explain(pieces) {
    const colors = pieces.map(item => item.color)
    const repeated = colors.find((color, i) => colors.indexOf(color) !== i)
    if (repeated) return `Repeating ${repeated} ties the pieces together.`
    const [first, second] = colors
    if (colors.every(color => related(first, color))) {
      return `Layer shades of ${first} and ${second} for a tonal look.`
    }
    const accents = colors.filter(color => !neutral.has(color))
    if (!accents.length) return "The neutral shades keep the look understated."
    if (accents.length === 1) return `A neutral base lets ${accents[0]} stand out.`
    return `Pair ${accents[0]} with ${accents[1]} for a bolder palette.`
  }

  function looks(items, anchorId, allowWish = false) {
    const anchor = items.find(item => item.id === anchorId)
    const fixed = slot(anchor?.category)
    if (!fixed) return []
    const canShop = allowWish && anchor.owned
    const outfits = []

    // Shortlist owned and wishlist pieces separately so even a large wishlist
    // cannot crowd out an owned option needed to finish an outfit.
    function shortlist(position) {
      const candidates = items.filter(item => slot(item.category) === position)
      candidates.sort((a, b) => pairing(anchor.color, b.color) - pairing(anchor.color, a.color))
      const owned = candidates.filter(item => item.owned).slice(0, 8)
      return canShop ? owned.concat(candidates.filter(item => !item.owned).slice(0, 4)) : owned
    }

    function complete(pools, pieces, shopping, score) {
      if (!pools.length) {
        // Average over pairs so separates and dresses compete on equal terms.
        const pairs = pieces.length * (pieces.length - 1) / 2
        outfits.push({ pieces, score: score / pairs })
        return
      }
      const [options, ...rest] = pools
      for (const item of options) {
        if (!item.owned && !shopping) continue
        const added = pieces.reduce((sum, piece) => sum + pairing(piece.color, item.color), 0)
        complete(rest, [...pieces, item], shopping && item.owned, score + added)
      }
    }

    for (const shape of [["top", "bottom", "shoes"], ["dress", "shoes"]]) {
      if (!shape.includes(fixed) && fixed !== "layer" && fixed !== "hat") continue
      const pools = shape.filter(position => position !== fixed).map(shortlist)
      complete(pools, [anchor], canShop, 0)
    }
    const includesWish = outfit => outfit.pieces.some(piece => !piece.owned)
    return outfits.sort((a, b) => (canShop && Number(includesWish(b)) - Number(includesWish(a))) || b.score - a.score).slice(0, 3)
      .map(({ pieces }) => ({ ids: pieces.map(item => item.id), reason: explain(pieces) }))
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
          const visual = anchor.similarity&&item.similarity?cosine(anchor.similarity,item.similarity):cosine(anchor.embedding, item.embedding)
          const a=anchor.details,b=item.details
          let detail=0
          if(a&&b){
            const distance=a.shape.reduce((sum,v,i)=>sum+Math.abs(v-b.shape[i]),0)/5
            detail=1-distance+(a.pattern===b.pattern ? .8 : 0)-Math.abs(a.texture[0]-b.texture[0])-Math.abs(a.texture[1]-b.texture[1])
          }
          if(anchor.brand&&anchor.brand.toLowerCase()===item.brand?.toLowerCase())detail+=1
          if(anchor.size&&anchor.size.toLowerCase()===item.size?.toLowerCase())detail+=.5
          return { id: item.id, category, score: 3 * category + 2 * visual + detail + (ignoreColor ? 0 : color) }
      })
      .sort((a, b) => b.score - a.score || b.category - a.category)
      .slice(0, 4).map(match => match.id)
  }

  globalThis.ClosetEngine = { slot, looks, similar }
  if (typeof module !== "undefined") module.exports = globalThis.ClosetEngine
})()
