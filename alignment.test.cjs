const test=require("node:test")
const assert=require("node:assert/strict")
const {measure,layout}=require("./alignment.js")

function mask(solid,width=100,height=160){
  const data=new Uint8ClampedArray(width*height*4)
  for(let y=0;y<height;y++)for(let x=0;x<width;x++)
    if(solid(x,y))data[(y*width+x)*4+3]=255
  return {data,width,height}
}

test("off-center shirt body is centered independently of extended sleeves",()=>{
  const shirt=measure(mask((x,y)=>y<45||x>=25&&x<85),"shirt")
  const {w,x}=layout("shirt",1.12,shirt)
  assert.ok(Math.abs(x+w*(.55-.5))<.01)
})
test("trouser cuffs follow leg spacing while the waist stays anchored",()=>{
  const pants=measure(mask((x,y)=>y<65||(x<32||x>=68)),"pants")
  assert.deepEqual(pants.cuffs,[.16,.84])
  assert.equal(pants.center,.5)
  assert.equal(layout("pants",.78,pants).h,400)
})
test("touching boots use heel and toe notches to bridge the closed middle",()=>{
  const pair=measure(mask((x,y)=>y>20&&y<130||x<48||x>52),"shoes")
  assert.equal(pair.seam.length,160)
  assert.equal(pair.seam[80],50)
})
test("single shoe and uncertain pair remain whole",()=>{
  assert.equal(measure(mask(()=>true),"shoes").seam,undefined)
  assert.equal(measure(mask((x,y)=>y>27||x<40||x>60),"shoes").seam,undefined)
})
