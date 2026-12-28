import {chromium} from 'playwright';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import fs from 'node:fs/promises';
await fs.mkdir('demo_frames',{recursive:true});
const srv=spawn(process.env.PYTHON || 'python',['demo_mac.py','--capture'],{stdio:['ignore','pipe','inherit']});
let browser;
try{
 const [url]=await Promise.race([once(srv.stdout,'data'),once(srv,'exit').then(()=>{throw Error('Model not available')})]);
 browser=await chromium.launch({channel:'chrome',headless:true});
 const pg=await browser.newPage({viewport:{width:1280,height:720}});
 await pg.goto(url.toString().trim());const observed=[];
 for (const key of ['a','b','c']){
  await pg.locator('#'+key).click();
  const box=pg.locator('textarea'),input=await box.inputValue(),btn=pg.getByRole('button',{name:'Predict rating'});
  const start=key==='b'?'The coffee tastes great '.length:0;
  await box.fill(input.slice(0,start));await box.focus();
  for(let j=0;j<10;j++){
    const a=start+Math.floor(j*(input.length-start)/10),b=start+Math.floor((j+1)*(input.length-start)/10);
    await pg.keyboard.insertText(input.slice(a,b));
    await pg.screenshot({path:'demo_frames/'+key+'-'+j+'.png',caret:'initial'});
  }
  if((await box.inputValue())!==input)throw Error('Typing failed');
  await btn.hover();await btn.focus();await pg.screenshot({path:'demo_frames/'+key+'-input.png'});
  const resp=pg.waitForResponse(r=>r.url().endsWith('/predict'));
  await pg.getByRole('button',{name:'Predict rating'}).click();
  const actual=await (await resp).json();await pg.locator('.result').first().waitFor();
  const ratings=await pg.locator('.out').allTextContents();
  if(Object.values(actual).some((v,i)=>Math.abs(v.reduce((a,b)=>a+b)-1)>1e-5||parseInt(ratings[i])!==v.indexOf(Math.max(...v))+1))throw Error('Prediction mismatch');
  if(await pg.locator('section').evaluate(e=>e.getBoundingClientRect().bottom)>719)throw Error('Content clipped');
  await pg.screenshot({path:'demo_frames/'+key+'-output.png'});
  observed.push({text:await pg.locator('textarea').inputValue(),ratings,probabilities:actual});
 }
 console.log(observed);await fs.writeFile('analysis/demo.json',JSON.stringify(observed,null,2));
}finally{if(browser)await browser.close();srv.kill()}
