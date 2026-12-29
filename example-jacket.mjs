// Original, non-personal test fixture. No input images or external libraries.
import { crc32, deflateSync } from "node:zlib"

function uint32(value) {
  const bytes = Buffer.alloc(4)
  bytes.writeUInt32BE(value)
  return bytes
}

function chunk(name, data) {
  const payload = Buffer.concat([Buffer.from(name), data])
  return Buffer.concat([uint32(data.length), payload, uint32(crc32(payload))])
}

export function jacketPng() {
  const size = 400
  const stride = size * 3 + 1
  const pixels = Buffer.alloc(size * stride, 255)
  for (let y = 0; y < size; y++) pixels[y * stride] = 0 // PNG filter: none

  function paint(color, points) {
    // Fill between pairs of scanline intersections, including concave shapes.
    for (let y = 0; y < size; y++) {
      const xs = []
      for (let i = 0; i < points.length; i++) {
        const [x1, y1] = points[i]
        const [x2, y2] = points[(i + 1) % points.length]
        if ((y1 > y) !== (y2 > y)) xs.push(Math.round(x1 + (y - y1) * (x2 - x1) / (y2 - y1)))
      }
      xs.sort((a, b) => a - b)
      for (let i = 0; i < xs.length; i += 2) {
        for (let x = xs[i]; x < xs[i + 1]; x++) pixels.writeUIntBE(color, y * stride + 1 + 3 * x, 3)
      }
    }
  }
  function both(color, points) {
    paint(color, points)
    paint(color, points.map(([x, y]) => [size - x, y]))
  }

  const olive = 0x697043, shade = 0x505735, light = 0x818654, dark = 0x353920
  both(shade, [[103,56],[68,77],[44,155],[15,335],[73,347],[106,158]])
  both(olive, [[98,61],[69,78],[46,155],[21,311],[67,320],[91,167]])
  both(light, [[20,315],[70,325],[69,327],[20,317]])
  both(shade, [[201,34],[164,33],[92,62],[102,153],[90,368],[201,373]])
  both(olive, [[200,37],[164,33],[95,64],[106,153],[94,362],[200,366]])
  both(light, [[101,248],[174,248],[173,321],[162,330],[109,327],[100,317]])
  both(olive, [[103,255],[171,255],[171,320],[162,328],[110,325],[102,316]])
  paint(light, [[225,122],[284,122],[284,181],[255,190],[225,181]])
  paint(olive, [[227,129],[282,129],[282,179],[255,187],[227,179]])
  paint(shade, [[190,69],[211,69],[211,370],[190,370]])
  paint(olive, [[192,69],[209,69],[209,370],[192,370]])
  paint(dark, [[157,26],[243,26],[229,56],[200,93],[171,56]])
  both(shade, [[159,26],[137,85],[192,78],[200,93]])
  both(light, [[159,26],[140,81],[192,76],[200,88]])
  for (let y = 99; y < 360; y += 49) {
    paint(0x302c20, [[195,y-3],[200,y-6],[205,y-3],[205,y+3],[200,y+6],[195,y+3]])
    paint(0xb29c69, [[197,y-2],[202,y-3],[201,y],[197,y+1]])
  }

  const header = Buffer.concat([uint32(size), uint32(size), Buffer.from([8, 2, 0, 0, 0])])
  return Buffer.concat([
    Buffer.from("89504e470d0a1a0a", "hex"), chunk("IHDR", header),
    chunk("IDAT", deflateSync(pixels)), chunk("IEND", Buffer.alloc(0))
  ])
}
