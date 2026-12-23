"use strict";
const $=id=>document.getElementById(id);
const ui=Object.fromEntries(["theme","modelStatus","camera","cameraPlaceholder","cameraState","recordTime","enable","record","stop","notice","output","emptyText","copy","clear","predictionLabel"].map(id=>[id,$(id)]));
let stream=null,recorder=null,chunks=[],started=0,timer=null,ready=false,busy=false,discard=false;
let browserModel=null,frames=[],frameTimer=null,lastFrameAt=0,frameGap=false;
const guide=$("mouthGuide"), loader=$("modelLoader"), picker=$("modelFile");
const cropCanvas=document.createElement("canvas");cropCanvas.width=80;cropCanvas.height=48;
const cropCtx=cropCanvas.getContext("2d",{willReadFrequently:true});
function cropRect(){const w=ui.camera.videoWidth,h=ui.camera.videoHeight;return {x:w*.35,y:h*.50,w:w*.30,h:h*.30}}
function positionGuide(){
  if(!stream||!ui.camera.videoWidth||local){guide.hidden=true;return}
  const vw=ui.camera.videoWidth,vh=ui.camera.videoHeight,b=ui.camera.getBoundingClientRect();
  const scale=Math.min(b.width/vw,b.height/vh),r=cropRect();
  guide.style.left=(b.width-vw*scale)/2+r.x*scale+"px";
  guide.style.top=(b.height-vh*scale)/2+r.y*scale+"px";
  guide.style.width=r.w*scale+"px";guide.style.height=r.h*scale+"px";guide.hidden=false;
}
function captureFrame(){
  if(!browserModel||!stream||!ui.camera.videoWidth)return;
  const now=performance.now();if(lastFrameAt&&now-lastFrameAt>120)frameGap=true;lastFrameAt=now;
  const r=cropRect();cropCtx.drawImage(ui.camera,r.x,r.y,r.w,r.h,0,0,80,48);
  const rgba=cropCtx.getImageData(0,0,80,48).data, value=new Float32Array(80*48);
  for(let i=0;i<value.length;i++)value[i]=(.299*rgba[4*i]+.587*rgba[4*i+1]+.114*rgba[4*i+2])/127.5-1;
  if(frames.length<200)frames.push(value);
}
function stopFrames(){clearInterval(frameTimer);frameTimer=null}
$("chooseModel").addEventListener("click",()=>picker.click());
picker.addEventListener("change",async()=>{
  if(!picker.files.length||busy||recorder?.state==="recording")return;
  busy=true;refresh();browserModel=null;setModel(false,"Loading private model");
  try{browserModel=await HushBrowser.load(picker.files[0]);setModel(true,"Private GRID model ready");notice("Ready. Align your mouth and record a six-word GRID sentence.")}
  catch(e){setModel(false,"Model unavailable");notice(e.message||"Cannot load model.")}
  finally{busy=false;picker.value="";refresh()}
});
const groups=[["bin","lay","place","set"],["blue","green","red","white"],["at","by","in","with"],"ABCDEFGHIJKLMNOPQRSTUVXYZ".split(""),["zero","one","two","three","four","five","six","seven","eight","nine"],["again","now","please","soon"]];
$("nextPrompt").addEventListener("click",()=>$("practiceSentence").textContent=groups.map(g=>g[Math.floor(Math.random()*g.length)]).join(" "));
window.addEventListener("resize",positionGuide);ui.camera.addEventListener("loadedmetadata",positionGuide);

const local=location.hostname==="localhost"||location.hostname==="127.0.0.1";
function setTheme(theme){document.documentElement.dataset.theme=theme;ui.theme.textContent=theme==="dark"?"Light mode":"Dark mode";try{localStorage.setItem("lipread-theme",theme)}catch{}}
let theme="light";try{theme=localStorage.getItem("lipread-theme")||"light"}catch{}setTheme(theme);
ui.theme.addEventListener("click",()=>setTheme(document.documentElement.dataset.theme==="dark"?"light":"dark"));
function notice(text){ui.notice.textContent=text}
function setModel(ok,label){ready=ok;ui.modelStatus.classList.toggle("ready",ok);ui.modelStatus.lastChild.textContent=label}
async function checkModel(){
  if(!local){loader.hidden=false;setModel(false,"Open private model");notice("Select the private GRID model bundle to enable actual predictions.");return}
  try{const r=await fetch("/api/status",{cache:"no-store"});if(!r.ok)throw Error();const data=await r.json();setModel(data.ready===true,data.ready?"Local checkpoint ready":"No checkpoint loaded");if(ready)notice("Local research checkpoint loaded. Predictions may be inaccurate.")}
  catch{setModel(false,"Model unavailable");notice("Start the local Python server with a trusted checkpoint.")}
}
function refresh(){const recording=recorder?.state==="recording";ui.enable.disabled=!!stream||busy;picker.disabled=busy||recording;$("chooseModel").disabled=picker.disabled;ui.stop.disabled=!stream;ui.record.disabled=!stream||busy||!window.MediaRecorder;ui.record.textContent=recording?"Finish recording":"Record";ui.cameraState.textContent=recording?"Recording":stream?"On":"Off"}
async function enable(){
  if(stream||busy)return;ui.enable.disabled=true;
  try{if(!navigator.mediaDevices?.getUserMedia)throw Error("Camera access requires HTTPS or localhost.");stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},frameRate:{ideal:25,max:30},facingMode:"user"},audio:false});ui.camera.srcObject=stream;ui.camera.hidden=false;ui.cameraPlaceholder.hidden=true;await ui.camera.play();positionGuide();notice(ready?"Camera ready. Record a short sentence.":"Camera preview ready. Recordings remain in this tab; no model is connected.");stream.getVideoTracks().forEach(track=>track.addEventListener("ended",stopCamera))}
  catch(e){stopCamera();notice(e.name==="NotAllowedError"?"Camera permission was denied. Allow camera access in your browser and try again.":e.message||"Camera unavailable.")}
  finally{refresh()}
}
function stopCamera(){discard=true;stopFrames();frames=[];guide.hidden=true;if(recorder?.state==="recording")recorder.stop();clearInterval(timer);stream?.getTracks().forEach(track=>track.stop());stream=null;ui.camera.srcObject=null;ui.camera.hidden=true;ui.cameraPlaceholder.hidden=false;ui.recordTime.hidden=true;refresh()}
function clearOutput(){ui.output.value="";ui.output.hidden=true;ui.emptyText.hidden=false;ui.emptyText.textContent="Your words will appear here.";ui.copy.disabled=true;ui.clear.disabled=true}
function startRecording(){
  if(!stream||busy)return;
  if(recorder?.state==="recording"){recorder.stop();return}
  let mime=["video/webm;codecs=vp8","video/webm","video/mp4"].find(type=>MediaRecorder.isTypeSupported(type));chunks=[];discard=false;clearOutput();
  try{recorder=new MediaRecorder(stream,mime?{mimeType:mime}:undefined);recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};recorder.onerror=()=>{discard=true;notice("Recording failed. Try again.")};recorder.onstop=finish;recorder.start();started=performance.now();frames=[];lastFrameAt=0;frameGap=false;if(browserModel)frameTimer=setInterval(captureFrame,40);ui.recordTime.hidden=false;ui.recordTime.textContent="00:00";timer=setInterval(()=>{const elapsed=Math.floor((performance.now()-started)/1000);ui.recordTime.textContent="00:"+String(elapsed).padStart(2,"0");if(elapsed>=8&&recorder.state==="recording")recorder.stop()},100);notice("Recording. Mouth a short sentence.");refresh()}
  catch(e){notice("Recording is not supported by this browser.");refresh()}
}
async function finish(){
  clearInterval(timer);stopFrames();ui.recordTime.hidden=true;
  const blob=new Blob(chunks,{type:recorder.mimeType});chunks=[];recorder=null;
  if(discard){frames=[];refresh();return}
  const seconds=(performance.now()-started)/1000;
  if(seconds<.7||!blob.size){frames=[];notice("Recording too short. Try a full sentence.");refresh();return}
  if(!ready){frames=[];notice("Camera test complete. The recording was discarded; there is no hosted model to transcribe it.");refresh();return}
  busy=true;refresh();notice("Transcribing locally…");
  try{let data;if(browserModel){if(frameGap)throw Error("Camera frames were interrupted. Keep the tab active and try again.");data={text:await HushBrowser.predict(browserModel,frames)}}else{const r=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":blob.type||"video/webm"},body:blob,signal:AbortSignal.timeout(90000)});data=await r.json();if(!r.ok)throw Error(data.error||"Prediction failed.");}ui.emptyText.hidden=true;ui.output.hidden=false;ui.output.value=data.text||"";ui.copy.disabled=!data.text;ui.clear.disabled=false;notice(data.text?"Unverified model prediction. Review it before copying.":"The model returned no characters. Try again.")}
  catch(e){notice(e.message||"Prediction failed.")}
  finally{frames=[];busy=false;refresh()}
}
ui.enable.addEventListener("click",enable);ui.stop.addEventListener("click",()=>{stopCamera();notice("Camera stopped.")});ui.record.addEventListener("click",startRecording);ui.clear.addEventListener("click",clearOutput);ui.copy.addEventListener("click",async()=>{try{await navigator.clipboard.writeText(ui.output.value);notice("Copied.")}catch{ui.output.select();notice("Select and copy the prediction manually.")}});window.addEventListener("pagehide",stopCamera);checkModel();refresh();
