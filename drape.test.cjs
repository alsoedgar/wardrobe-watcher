const test=require("node:test")
const assert=require("node:assert/strict")
require("./drape.js")
test("press attenuates a fold but leaves the original, clear background and alpha intact",()=>{
  const width=180,height=180,data=new Uint8ClampedArray(width*height*4)
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const value=x<15?0:Math.abs(x-90)<4?81:110
    data.set([value,value,value,x<15?0:255],(y*width+x)*4)
  }
  const input={width,height,data},before=data.slice()
  assert.equal(Drape.press(input,0),input)
  const out=Drape.press(input,.9).data
  assert.ok(out[90*4]>data[90*4])
  assert.deepEqual(data,before)
  assert.deepEqual(out.slice(0,4*16),data.slice(0,4*16))
  for(let i=3;i<out.length;i+=4)assert.equal(out[i],data[i])
})
test("high contrast print keeps its hard edge",()=>{
  const data=new Uint8ClampedArray(100*100*4)
  for(let i=0;i<10000;i++){
    const v=i%100<50?8:248
    data.set([v,v,v,255],i*4)
  }
  const out=Drape.press({data,width:100,height:100},1).data
  assert.ok(out[50*4]-out[49*4]>230)
})
