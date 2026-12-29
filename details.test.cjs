const test=require("node:test")
const assert=require("node:assert/strict")
require("./pieces.js")
require("./details.js")
const {similar}=require("./wardrobe-engine.js")
function sample(fn){
  const data=new Uint8ClampedArray(112*112*4)
  for(let y=0;y<112;y++)for(let x=0;x<112;x++){
    const v=fn(x,y)?230:18
    data.set([v,v,v,255],4*(112*y+x))
  }
  return Fabric.analyze({width:112,height:112,data})
}
test("directional and crossed patterns",()=>{
  assert.equal(sample(()=>false).pattern,"")
  assert.equal(sample(x=>x%16<8).pattern,"vertical stripe")
  assert.equal(sample((x,y)=>y%16<8).pattern,"horizontal stripe")
  assert.equal(sample((x,y)=>(x%8<4)!==(y%8<4)).pattern,"plaid")
})
test("tag text separates the style and size",()=>{
  assert.deepEqual(Fabric.tag("PINE CITY\nSTYLE AB-3214\nSIZE M"),{brand:"PINE CITY AB-3214",size:"M"})
  assert.deepEqual(Fabric.tag("DO NOT BLEACH\nTUMBLE DRY LOW\nRN12345\nNORTH LOOM\nMODEL NL-99\nSIZE L"),{brand:"NORTH LOOM NL-99",size:"L"})
})
test("matching texture wins for otherwise identical closet items",()=>{
  const a={id:"first",category:"shirt",color:"black",details:sample(x=>x%16<8)}
  const other={...a,id:"other",details:sample(()=>true)}
  assert.deepEqual(similar([a,other,{...a,id:"same"}],a.id),["same","other"])
})
