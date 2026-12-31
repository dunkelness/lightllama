// Browser-only contract smoke: mock responses, no real model downloads or file operations.
const { chromium } = require("playwright");
const http = require("http"), fs = require("fs"), path = require("path");
const assert = require("node:assert/strict");
const assets = path.resolve(__dirname,"../cmd/lightllama/webui");
(async()=>{
 let received=[], browser;
 const server=http.createServer((req,res)=>{
  if(req.url==="/web/api/models"){res.setHeader("content-type","application/json");res.end(JSON.stringify({version:"test",default:"qwen4:35b-a3b",models:[{name:"qwen4:35b-a3b",installed:true,kind:"moe",size_gb:19.8}]}));return}
  if(req.url==="/web/api/telemetry"){res.setHeader("content-type","application/json");res.end(JSON.stringify({processes:[{pid:123,model:{name:"Qwen"},activity:{phase:"decode",active_requests:1,tok_per_s:2.3},gpu:{backend:"metal",command_duty_percent:51},system:{cpus:8,cpu_percent:20},process:{cpu_percent:160}}]}));return}
  if(req.url==="/api/chat"||req.url==="/web/api/agent"){let b="";req.on("data",d=>b+=d);req.on("end",()=>{received.push([req.url,JSON.parse(b)]);res.setHeader("Content-Type","application/x-ndjson");res.end(req.url==="/api/chat"?'{"message":{"content":"Hola Santos"},"done":false}\n{"done":true}\n':'{"type":"stdout","text":"list/read"}\n{"type":"done"}\n')});return}
  const files={"/":"index.html","/app.js":"app.js","/style.css":"style.css"},file=files[req.url],types={".html":"text/html",".js":"text/javascript",".css":"text/css"};
  if(!file){res.statusCode=404;res.end();return}
  res.setHeader("content-type",types[path.extname(file)]);res.end(fs.readFileSync(path.join(assets,file)));
 });
 await new Promise(r=>server.listen(0,"127.0.0.1",r));
 try {
  browser=await chromium.launch({executablePath:process.env.CHROME_BIN||undefined,headless:true,args:["--no-sandbox"]});
  const page=await browser.newPage({viewport:{width:1280,height:840}}),errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.goto("http://127.0.0.1:"+server.address().port);
  await page.waitForFunction(()=>document.querySelector("#model").value==="qwen4:35b-a3b");
  await page.locator("#prompt").fill("Hola");await page.locator("#send").click();await page.getByText("Hola Santos").waitFor();
  await page.locator("[data-tab=monitor]").click();await page.getByText("GPU Metal").waitFor();
  await page.locator("nav [data-tab=about]").click();await page.getByText("Modelos más grandes que tu memoria.").waitFor();await page.getByText("Velocidad media sostenida; aún no validada").waitFor();
  await page.locator("#addProject").click();await page.locator("#projectName").fill("Calc");await page.locator("#projectRoot").fill("/tmp/calc");await page.getByRole("button",{name:"Crear proyecto"}).click();
  await page.locator("#agentMode").check();await page.locator("#prompt").fill("Lista archivos");await page.locator("#send").click();await page.getByText("list/read",{exact:true}).waitFor();
  assert.equal(received[1][1].root,"/tmp/calc");assert.equal(received[1][1].allow_writes,false);assert.deepEqual(errors,[]);
  console.log("PASS browser smoke: streamed chat, graphical monitor, project, read-only agent");
 }finally{if(browser)await browser.close();await new Promise(r=>server.close(r))}
})().catch(e=>{console.error(e);process.exit(1)});
