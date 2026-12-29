// A development check for the shopping part of the plan. Node 22.2+, no packages.
// Default: offline. --live sends a fixed text query. --sample-image sends a
// non-personal illustration instead. --combined uses both for the US market.
// No user photos, input files, accounts, tokens or checkout requests are used.
import assert from "node:assert/strict"
import { jacketPng } from "./example-jacket.mjs"

const query = "olive green chore jacket"
const profile = "https://shopify.dev/ucp/agent-profiles/examples/2026-08-25/valid-with-capabilities.json"
const endpoint = "https://catalog.shopify.com/api/ucp/mcp"

function searchLinks(text) {
  const amazon = new URL("https://www.amazon.com/s")
  const ebay = new URL("https://www.ebay.com/sch/i.html")
  amazon.searchParams.set("k", text)
  ebay.searchParams.set("_nkw", text)
  return [amazon.href, ebay.href]
}

function extractOffers(payload) {
  if (payload?.error || payload?.result?.isError) throw Error("Catalog request declined")
  const products = payload?.result?.structuredContent?.products
  if (!Array.isArray(products)) throw Error("Unexpected response format")
  const urls = new Set()
  for (const product of products) {
    if (!Array.isArray(product?.variants)) continue
    for (const v of product.variants) {
      if (v?.availability?.available === false || typeof v?.url !== "string") continue
      if (!/^https:\/\//i.test(v.url) || /[\s\p{C}]/u.test(v.url)) continue
      const url = URL.parse(v.url)
      if (!url || url.username || url.password) continue
      urls.add(v.url) // preserve the provider's attribution and variant parameters
      break
    }
  }
  return [...urls]
}

function catalogInput(sampleImage, combined = false) {
  const input = sampleImage
    ? { like: [{ image: { content_type: "image/png", data: jacketPng().toString("base64") } }] }
    : { query }
  return {
    ...input, ...(combined ? {query} : {}), view: "compact", filters: { available: true },
    context: { address_country: "US" }, pagination: { limit: 3 }
  }
}

async function search(sampleImage, combined) {
  const response = await fetch(endpoint, {
    method: "POST",
    redirect: "error",
    headers: { "Content-Type": "application/json", Accept: "application/json, text/event-stream" },
    signal: AbortSignal.timeout(15000),
    body: JSON.stringify({
      jsonrpc: "2.0", id: 1, method: "tools/call",
      params: {
        name: "search_catalog",
        arguments: {
          meta: { "ucp-agent": { profile } },
          catalog: catalogInput(sampleImage, combined)
        }
      }
    })
  })
  if (!response.ok) throw Error("HTTP " + response.status)
  const body = await response.text()
  if (response.headers.get("content-type")?.includes("text/event-stream")) {
    for (const line of body.split(/\r?\n/)) {
      if (!line.startsWith("data:")) continue
      const message = JSON.parse(line.slice(5))
      if (message.id === 1) return extractOffers(message)
    }
    throw Error("Missing catalog message")
  }
  return extractOffers(JSON.parse(body))
}

function checkOffline() {
  const example = "https://example.org/product?variant=1&ref=test"
  const result = variants => ({ result: { structuredContent: { products: [{ variants }] } } })
  assert.deepEqual(extractOffers(result([
    { url: "javascript:void(0)" }, { url: "https://name@example.org/" },
    { url: "https://example.org/gone", availability: { available: false } },
    { checkout_url: "https://example.org/checkout" }, { url: example }
  ])), [example])
  assert.deepEqual(extractOffers(result([])), [])
  assert.throws(() => extractOffers({ error: {} }))
  const special = "blue & tan + white"
  const [amazon, ebay] = searchLinks(special)
  assert.equal(new URL(amazon).searchParams.get("k"), special)
  assert.equal(new URL(ebay).searchParams.get("_nkw"), special)
  const textOnly = catalogInput(false)
  assert.equal(textOnly.query, query)
  assert.ok(!("like" in textOnly))
  const imageOnly = catalogInput(true)
  assert.ok(!("query" in imageOnly))
  assert.equal(imageOnly.like.length, 1)
  assert.deepEqual(catalogInput(true, true), {...imageOnly, query})
  const { image } = imageOnly.like[0]
  assert.equal(image.content_type, "image/png")
  const png = Buffer.from(image.data, "base64")
  assert.equal(png.toString("hex", 0, 8), "89504e470d0a1a0a")
  assert.equal(png.readUInt32BE(16), 400)
  assert.equal(png.readUInt32BE(20), 400)
  console.log("Offline checks passed using sample data.")
}

checkOffline()
console.log("US retailer searches (not individual products):", ...searchLinks(query))
const mode = process.argv[2]
if (process.argv.length > 3 || (mode !== undefined && !["--live", "--sample-image", "--combined"].includes(mode))) {
  console.error("Usage: node catalog-check.mjs [--live | --sample-image | --combined]")
  process.exitCode = 1
} else if (mode) {
  try {
    console.log("Sending a fixed sample to Shopify.", mode)
    const urls = await search(mode !== "--live", mode === "--combined")
    if (!urls.length) throw Error("No product links found")
    console.log("Shopify product candidates, unverified visual match:")
    for (const url of urls) console.log(url)
  } catch (error) {
    console.error("Catalog unavailable. Use the search links above.", error.cause?.code ?? error.message)
    process.exitCode = 1
  }
}
