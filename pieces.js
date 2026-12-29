// Front-view paper wardrobe. Coordinates are in a common scale, with x = 0
// on the center seam. Only validated color values enter the generated SVG.
;(() => {
  const colors = Object.freeze({
    black: "#292928", charcoal: "#4c4c4d", gray: "#94938f", white: "#faf9f4",
    cream: "#eadfc9", tan: "#bd9a6e", brown: "#79523e", olive: "#70704c",
    green: "#3f7457", teal: "#368785", navy: "#343f56", blue: "#5579a4",
    "light blue": "#adcadf", burgundy: "#7d3444", red: "#b44236", pink: "#da9f9e",
    purple: "#8d72a3", orange: "#d48143", yellow: "#debd57"
  })
  const sizes = {
    outwear: [336,306], shirt: [304,286], "t-shirt": [304,274], longsleeve: [310,282],
    dress: [288,445], pants: [222,400], shorts: [230,200], skirt: [262,250],
    shoes: [200,115], hat: [160,88]
  }
  let serial = 0

  function drawPiece(category, color) {
    if (typeof category !== "string" || !Object.hasOwn(sizes, category)) category = "t-shirt"
    const [width, height] = sizes[category]
    const key = typeof color === "string" ? color.trim().toLowerCase() : ""
    const base = Object.hasOwn(colors, key) ? colors[key]
      : /^#[a-f\d]{6}$/.test(key) ? key
      : /^#[a-f\d]{3}$/.test(key) ? key.replace(/[a-f\d]/g, x => x + x) : colors.gray

    const tint = amount => "#" + base.slice(1).match(/../g).map(hex => {
      const value = parseInt(hex, 16)
      return Math.round(value + amount * (amount < 0 ? value : 255 - value)).toString(16).padStart(2,"0")
    }).join("")
    const uid = "ww-piece-" + (++serial)
    const shadow = tint(-.38), edge = tint(-.48), thread = tint(.37)
    function gradient(name, stops, vertical = false) {
      const axis = vertical ? 'x2="0%" y2="100%"' : 'x2="100%" y2="0%"'
      return `<linearGradient id="${uid}-${name}" ${axis}>${stops.map(([at,t]) =>
        `<stop offset="${at}%" stop-color="${tint(t)}"/>`).join("")}</linearGradient>`
    }
    const defs = gradient("cloth", [[0,-.19],[8,-.04],[25,.09],[47,0],[54,.035],[80,-.04],[96,-.13],[100,-.2]])
      + gradient("fold", [[0,.14],[60,0],[100,-.15]], true)
      + gradient("sleeve", [[0,-.08],[26,.08],[57,-.02],[100,-.26]])
    const cloth = `url(#${uid}-cloth)`, fold = `url(#${uid}-fold)`, sleeve = `url(#${uid}-sleeve)`

    const shape = (d, fill = cloth, stroke = edge, sw = 1.35) =>
      `<path d="${d}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`
    const line = (d, stroke = shadow, sw = 1) => shape(d, "none", stroke, sw)
    const stitch = d => `<path d="${d}" fill="none" stroke="${thread}" stroke-width=".88" stroke-dasharray="2.2 2.3"/>`
    const wash = (d, opacity = .1, color = "#100e0a") => `<path d="${d}" opacity="${opacity}" fill="${color}"/>`
    const mirror = content => content + `<g transform="scale(-1 1)">${content}</g>`
    const repeat = (n, draw) => Array.from({length:n}, (_,i) => draw(i)).join("")
    const button = (x, y, r = 3.6, fill = "#e7ddc3") => `<g transform="translate(${x} ${y})">
      <circle cy="1.6" r="${r+.7}" fill="#140f09" opacity=".25"/>
      <circle r="${r}" fill="${fill}" stroke="#514634" stroke-width=".95"/>
      <path d="M-1 0h.1M1 0h.1" stroke="#44392b" stroke-width="1.3"/>
    </g>`
    const label = (x,y) => `<g transform="translate(${x} ${y})">
      <rect x="-10" y="-4" width="20" height="8" rx="1" fill="#eee8d7"/>
      ${line("M-6 -1h12M-4 1.5h8","#968970",.88)}</g>`
    function jacket() {
      const arms = shape("M-113 34Q-136 37 -146 62L-155 140Q-160 158 -156 166L-166 262L-116 274L-103 185L-93 100Z", sleeve)
        + wash("M-104 85L-120 170L-142 179L-122 176L-147 261L-115 268Z",.13)
        + line("M-116 108L-128 165L-144 259M-151 158L-135 165")
        + shape("M-165 255L-116 265L-120 289L-166 280Z",fold)
        + stitch("M-161 259L-120 268M-162 277L-123 286")
        + button(-130,276,3.2,"#bf9965")
      const body = shape("M-38 6L-113 34Q-90 78 -101 139L-106 296Q-66 303 -30 303L-19 178L-27 88Z")
        + wash("M-99 94Q-95 154 -70 187Q-90 177 -97 155L-98 289L-104 295Z",.19)
        + line("M-109 36Q-87 80 -97 139L-101 291M-102 290L-32 296")
        + stitch("M-105 37Q-84 81 -94 139M-102 294L-35 300")
        + shape("M-41 65L-32 177L-43 302L-30 303L-19 178L-29 64Z",fold,shadow,.85)
        + stitch("M-38 70L-29 177L-40 299M-32 300L-22 178L-30 76")
        + wash("M-94 183L-43 182L-44 267L-55 277L-83 276L-94 267Z",.17)
        + shape("M-94 181L-43 179L-46 262L-55 271L-84 269L-94 261Z",fold)
        + line("M-94 191L-43 189")
        + stitch("M-91 185L-46 183L-49 260L-56 268L-83 266L-91 259Z")
      const collar = wash("M-42 3L-77 67L-34 55L-26 82Z",.15)
        + shape("M-37 3L-55 12L-76 61L-36 49L-26 75Z",fold)
        + stitch("M-39 7L-52 15L-71 56L-35 45")
      return shape("M-40 4Q0 0 40 4L36 15Q0 10 -36 15Z",shadow)
        + stitch("M-36 6Q0 3 36 6")
        + mirror(arms) + mirror(body)
        + shape("M43 84L88 84L88 128L80 136L51 136L43 128Z",fold)
        + stitch("M46 88H85V126L79 133H52L46 126Z")
        + shape("M42 82H89V94L65 102L42 94Z",fold) + button(65,94,3,"#be9863")
        + label(69,124)
        + repeat(5, i => button([-33,-30,-26,-29,-35][i],87+i*47,4.2,"#c39b68"))
        + line("M30 87h6M26 134h7M23 181h6M27 228h6M31 275h7",edge,2)
        + mirror(collar)
    }

    function shirt() {
      const arms = shape("M-98 31Q-112 33 -117 63L-137 157Q-142 167 -140 178L-150 244L-113 253L-91 161L-78 77Z",sleeve)
        + wash("M-137 159L-108 145L-118 164L-107 172L-120 174L-129 242L-114 246L-94 120Z")
        + line("M-146 240L-139 203M-131 243L-121 223M-133 173L-109 167")
        + shape("M-148 237L-113 244L-117 269L-150 262Z",fold)
        + stitch("M-145 241L-116 247L-119 266L-147 260Z") + button(-124,256,3)
      const collar = shape("M-35 4Q0 0 35 4L30 25L0 52L-30 25Z",shadow)
        + label(0,13)
        + mirror(wash("M-34 9L-54 66L-11 48L-2 57Z",.16)
        + shape("M-34 4L-47 15L-52 60L-13 43L0 52Z",fold)
        + stitch("M-36 10L-44 17L-49 55L-13 39"))
      return mirror(arms)
        + shape("M-33 6L-99 31Q-83 77 -91 125Q-87 215 -96 250Q-81 252 -66 267Q-55 283 0 284Q55 283 66 267Q81 252 96 250Q87 215 91 125Q83 77 99 31L33 6L0 50Z")
        + mirror(line("M-96 31Q-80 80 -87 126M-91 245Q-79 246 -63 263Q-51 279 0 279")
          + wash("M-88 114Q-85 167 -58 176L-79 169L-69 252L-88 243Q-80 193 -88 114Z")
          + wash("M-36 56Q-26 95 -38 167Q-18 100 -36 56Z",.13,"white"))
        + shape("M-7 42H7V283H-7Z",fold,shadow,.85)
        + stitch("M-4 49V279M4 49V279")
        + shape("M28 87H72V129L50 138L28 129Z",fold,shadow,1)
        + stitch("M31 90H69V127L50 135L31 127Z") + line("M29 95H72")
        + collar + repeat(6,i=>button(0,56+i*40,3.2))
    }

    function knit(long) {
      const arm = long
        ? shape("M-38 6L-102 25Q-116 31 -121 59L-138 149L-142 157L-141 168L-153 246L-113 255L-89 127L-68 64Z",sleeve)
          + wash("M-97 85Q-103 141 -135 146L-112 151L-127 169L-112 162L-133 246L-113 251Z",.17)
          + shape("M-150 240L-113 247L-119 278L-153 271Z",fold)
          + repeat(7, i=>line(`M${-146+i*4.8} ${243+i}l-3 25`,shadow,.56))
        : shape("M-94 24Q-108 24 -115 37L-150 91L-105 118L-87 94L-71 60Z",sleeve)
          + line("M-146 85L-101 112") + stitch("M-144 83L-100 110")
          + wash("M-92 55L-115 104L-88 93Z",.16)
      const body = long
        ? "M-38 6Q-50 33 -72 56Q-91 80 -96 117L-99 252Q-81 264 0 264Q81 264 99 252L96 117Q91 80 72 56Q50 33 38 6Z"
        : "M-37 4L-98 25Q-82 68 -93 111Q-87 182 -96 264Q-62 272 0 272Q62 272 96 264Q87 182 93 111Q82 68 98 25L37 4Z"
      const finish = long
        ? shape("M-94 252Q0 266 94 252L91 275Q0 285 -91 275Z",fold)
          + repeat(37,i=>line(`M${(i-18)*4.8} ${261-6*((i-18)/18)**2}v17`,shadow,.57))
          + mirror(stitch("M-33 10Q-44 36 -68 59Q-87 83 -91 119") + line("M0 64L-21 34",shadow,.9))
        : mirror(line("M-94 27Q-78 68 -89 111M-92 257Q-62 265 0 265")
          + stitch("M-90 260Q-64 268 0 268"))
      return mirror(arm) + shape(body)
        + mirror(wash("M-91 112Q-73 134 -55 141L-83 135Q-85 205 -69 252L-92 249Q-83 177 -91 112Z")
          + wash("M-37 37Q-52 96 -37 162Q-45 89 -27 42Z",.1,"white"))
        + finish
        + shape("M-38 4Q0 1 38 4Q33 36 0 36Q-33 36 -38 4Z",shadow)
        + label(0,13)
        + shape("M-43 6L-34 3Q-28 28 0 28Q28 28 34 3L43 6Q36 38 0 38Q-36 38 -43 6Z",fold)
        + stitch("M-40 7Q-33 35 0 35Q33 35 40 7")
    }

    function dress() {
      return mirror(shape("M-87 25Q-118 34 -141 92L-103 107L-70 67Z",sleeve)
        + stitch("M-137 88L-102 102"))
        + shape("M-34 3L-91 26Q-78 59 -95 100L-73 166Q-114 260 -141 421Q-84 443 0 443Q84 443 141 421Q114 260 73 166L95 100Q78 59 91 26L34 3L0 82Z")
        + mirror(wash("M-69 171Q-74 238 -123 420L-102 427Q-71 287 -69 171Z",.16)
          + wash("M-34 167Q-52 211 -64 435L-36 438Q-56 329 -34 167Z",.14)
          + wash("M-48 177Q-74 277 -91 426Q-65 337 -48 177Z",.13,"white")
          + line("M-87 27Q-75 58 -90 101M-41 162L-50 94L-49 162M-137 414Q-82 436 0 436")
          + stitch("M-135 418Q-84 439 0 439"))
        + line("M-36 5L0 86L69 166M38 5L3 87")
        + shape("M-76 156Q0 166 76 156L75 176Q0 185 -75 176Z",fold)
        + stitch("M-73 159Q0 169 73 159M-73 173Q0 182 73 173")
        + shape("M-17 160H17V182H-17Z","none","#bd9c5c",3.5)
        + line("M0 171H18","#d4b778",2.5)
    }

    function denim(short) {
      const silhouette = short
        ? "M-91 3Q-109 53 -113 180L-11 187L0 104L11 187L113 180Q109 53 91 3Q0 11 -91 3Z"
        : "M-92 3Q-115 98 -106 204L-99 396L-19 398L-12 229L0 109L12 229L19 398L99 396L106 204Q115 98 92 3Q0 11 -92 3Z"
      const seams = short
        ? shape("M-113 169L-10 176L-12 198L-113 191Z",fold)
          + stitch("M-110 187L-15 194")
        : line("M-92 24Q-111 106 -102 205L-95 394M-23 395L-16 229L-4 108M-98 382L-18 384")
          + stitch("M-96 386L-22 388M-20 380L-14 228L-3 115")
          + wash("M-95 138L-91 389L-80 389L-91 242L-55 226L-88 231Z",.1)
          + wash("M-52 135L-55 211L-37 301L-45 236L-36 221Z",.09,"white")
          + wash("M-21 372L-80 366L-21 361Z")
      const pockets = shape("M-94 22H-44Q-57 61 -101 68Z",fold,shadow)
        + line("M-40 22Q-51 64 -101 72") + stitch("M-37 23Q-46 67 -99 75")
        + wash("M-96 81Q-71 92 -24 89L-87 95L-32 119Z",.12)
        + button(-49,27,2.6,"#bf8c60") + button(-96,65,2.5,"#bf8c60")
      return shape(silhouette) + mirror(seams + pockets)
        + shape("M-91 3Q0 11 91 3L95 24Q0 32 -95 24Z",fold)
        + stitch("M-88 6Q0 14 88 6M-91 21Q0 29 91 21")
        + mirror(shape("M-65 3L-55 4L-58 30L-68 29Z",fold) + stitch("M-63 7L-65 26M-58 7L-60 26"))
        + line("M-6 8V80Q-6 97 0 106M16 29V75Q16 92 0 98")
        + stitch("M13 29V73Q13 92 0 94")
        + button(3,17,5,"#c09162")
    }

    function skirt() {
      return shape("M-85 3Q0 10 85 3Q108 73 129 232Q0 263 -129 232Q-108 73 -85 3Z")
        + mirror(wash("M-78 23Q-95 63 -117 232L-99 236Z",.15)
          + wash("M-48 24Q-50 111 -74 240L-54 242Q-44 103 -48 24Z")
          + wash("M-25 24Q-18 100 -40 242L-26 242Q-10 113 -25 24Z",.13,"white")
          + line("M-44 19Q-44 133 -68 244M-126 225Q-54 240 0 240")
          + stitch("M-127 228Q-59 243 0 243"))
        + shape("M-85 3Q0 10 85 3L90 24Q0 32 -90 24Z",fold)
        + shape("M-9 7H9V248H-9Z",fold,shadow,.85)
        + stitch("M-6 12V244M6 12V244")
        + repeat(6,i=>button(0,17+i*41,4,"#c6945c"))
    }

    function sneakers() {
      const rubber = "#f0ecdf"
      return mirror(`<g transform="translate(-49 0) rotate(11 0 58)">`
        + shape("M-33 18Q-40 54 -41 79Q-41 113 0 113Q41 113 41 79L33 18Z",rubber,"#807b6e")
        + shape("M-33 16Q-42 56 -39 86Q-35 104 0 104Q35 104 39 86Q42 56 33 16Q29 3 0 3Q-29 3 -33 16Z")
        + shape("M-27 19Q-26 7 0 7Q26 7 27 19L17 49H-17Z",shadow)
        + shape("M-15 63L-18 19Q0 10 18 19L15 63Z",fold) + label(0,24)
        + mirror(stitch("M-29 20L-17 54Q-19 67 -35 73M-34 55L-24 52"))
        + repeat(4,i=>{
          const y = 32+i*8, x=20-i
          return line(`M-${x} ${y}H${x}`,"#4c4538",5.5)
            + line(`M-${x} ${y}H${x}`,rubber,3.4)
        })
        + shape("M-38 80Q0 54 38 80Q38 101 0 101Q-38 101 -38 80Z",fold)
        + stitch("M-35 82Q0 59 35 82")
        + "</g>")
    }

    function cap() {
      return shape("M-73 61Q-71 5 0 4Q71 5 73 61L64 66H-64Z")
        + mirror(line("M0 4Q-36 12 -39 55") + stitch("M-5 5Q-39 14 -42 56")
          + `<circle cx="-49" cy="30" r="2.4" fill="${edge}" stroke="${thread}"/>`)
        + shape("M-7 6Q-6 0 0 1Q6 0 7 6Z",fold)
        + shape("M-73 59Q0 40 73 59L78 74Q76 83 55 85Q0 72 -55 85Q-76 83 -78 74Z",fold)
        + line("M-76 70Q0 51 76 70M-76 75Q0 57 76 75",shadow,.82)
        + stitch("M-73 79Q0 63 73 79")
    }

    const draw = {
      outwear: jacket, shirt, "t-shirt": () => knit(false), longsleeve: () => knit(true),
      dress, pants: () => denim(false), shorts: () => denim(true), skirt, shoes: sneakers, hat: cap
    }
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" aria-hidden="true">
      <defs>${defs}</defs>
      <g transform="translate(${width/2} 0)" stroke="none" stroke-linejoin="round" stroke-linecap="round">${draw[category]()}</g>
    </svg>`
  }

  globalThis.pieceColors = colors
  globalThis.drawPiece = drawPiece
})()
