const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const path=require('node:path');
(async()=>{
 const portable=process.env.PORTABLE_CHROMIUM_MODULE ? require(process.env.PORTABLE_CHROMIUM_MODULE) : null;
 const browser=await chromium.launch(portable ? {executablePath:await portable.executablePath(),headless:true,args:portable.args} : {headless:true});
 const result=[];
 const page=await browser.newPage();
 for (const [width,height] of [[390,844],[768,900],[1440,1000]]) {
  await page.setViewportSize({width,height});
  const errors=[];let remote=0;
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(!r.url().startsWith('file:'))remote++});
  await page.goto('file://'+path.resolve(process.argv[2]||'evidence_acoustic/evaluation.html'));
  const v=await page.evaluate(()=>({scroll:document.documentElement.scrollWidth,width:innerWidth,tables:document.querySelectorAll('table').length,focusableTables:Array.from(document.querySelectorAll('.tableholder')).every(e=>e.tabIndex===0),h1:document.querySelector('h1').textContent}));
  assert.equal(v.scroll,v.width);assert.equal(v.tables,3);assert(v.focusableTables);assert.equal(errors.length,0);assert.equal(remote,0);
  await page.screenshot({path:`private/evidence_${width}.png`,fullPage:true});
  result.push({width,height,overflow:false,tableCount:v.tables,tableKeyboardFocus:v.focusableTables,pageErrors:errors.length,remoteRequests:remote});
  page.removeAllListeners('pageerror');page.removeAllListeners('request');
 }
 await browser.close();
 console.log(JSON.stringify(result,null,2));
})().catch(e=>{console.error(e);process.exit(1)});
