"use strict";
// Original CTC decoder port; the runtime is the standard ONNX Runtime Web library.
(() => {
const CHARS=" abcdefghijklmnopqrstuvwxyz0123456789'", CLASSES=CHARS.length+1;
const NEG=-Infinity;
const logadd=(a,b)=>a===NEG?b:b===NEG?a:Math.max(a,b)+Math.log1p(Math.exp(-Math.abs(a-b)));
function decode(logits,frames,lm,beamSize=16,lmWeight=.15,lengthBonus=.2){
  if(logits.length!==frames*CLASSES)throw Error("Unexpected model output.");
  const counts=lm?.counts||{}, n=lm?.order||1, smooth=lm?.smoothing||.15;
  const alphabet=CHARS.length+1, sum=c=>Object.values(c).reduce((a,b)=>a+b,0);
  const totals=new Map(Object.entries(counts).map(([k,v])=>[k,sum(v)]));
  const probs=new Map(), scores=new Map([["",0]]);
  function next(prefix,token){
    if(!lm)return 0;
    const context=n>1?("^".repeat(n-1)+prefix).slice(-(n-1)):"";
    const key=context+"\0"+token;
    if(probs.has(key))return probs.get(key);
    const base=counts[""]||{};
    let p=((base[token]||0)+smooth)/((totals.get("")||0)+smooth*alphabet);
    for(let i=1;i<=context.length;i++){
      const ctx=context.slice(-i), c=counts[ctx]||{}, t=totals.get(ctx)||0;
      if(t){const w=t/(t+10);p=w*((c[token]||0)+smooth)/(t+smooth*alphabet)+(1-w)*p}
    }
    const result=Math.log(p);probs.set(key,result);return result;
  }
  function prior(prefix){
    if(scores.has(prefix))return scores.get(prefix);
    const p=prior(prefix.slice(0,-1))+lmWeight*next(prefix.slice(0,-1),prefix.at(-1))+lengthBonus;
    scores.set(prefix,p);return p;
  }
  let beam=new Map([["",[0,NEG]]]);
  for(let t=0;t<frames;t++){
    const a=logits.subarray(t*CLASSES,(t+1)*CLASSES);
    const top=Array.from({length:CLASSES},(_,i)=>i).sort((i,j)=>a[j]-a[i]||j-i).slice(0,beamSize+1);
    const updated=new Map();
    function add(prefix,b=NEG,p=NEG){const [pb,pn]=updated.get(prefix)||[NEG,NEG];updated.set(prefix,[logadd(pb,b),logadd(pn,p)])}
    // Per-frame log-softmax normalization is a common constant across paths.
    for(const [prefix,[pb,pn]] of beam){
      const total=logadd(pb,pn);add(prefix,total+a[0]);
      for(const i of top){if(!i)continue;const token=CHARS[i-1], p=a[i];
        if(prefix.endsWith(token)){add(prefix,NEG,pn+p);add(prefix+token,NEG,pb+p)}
        else add(prefix+token,NEG,total+p);
      }
    }
    beam=new Map([...updated].sort((a,b)=>(logadd(...b[1])+prior(b[0]))-(logadd(...a[1])+prior(a[0]))).slice(0,beamSize));
  }
  return [...beam].sort((a,b)=>(logadd(...b[1])+prior(b[0])+lmWeight*next(b[0],"$"))-(logadd(...a[1])+prior(a[0])+lmWeight*next(a[0],"$")))[0][0].trim().replace(/\s+/g," ");
}
async function load(file){
  if(!file||file.size>10*1024*1024)throw Error("Choose the private Hush model bundle (under 10 MB).");
  if(!globalThis.ort)throw Error("Browser inference runtime did not load. Refresh and try again.");
  const data=JSON.parse(await file.text());
  if(data.format!=="hush-grid-browser-v1"||typeof data.onnx!=="string"||!data.lm?.counts)throw Error("Not a Hush GRID model bundle.");
  const bytes=Uint8Array.from(atob(data.onnx),c=>c.charCodeAt(0));
  globalThis.ort.env.wasm.numThreads=1;
  globalThis.ort.env.wasm.wasmPaths="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
  const session=await ort.InferenceSession.create(bytes,{executionProviders:["wasm"],graphOptimizationLevel:"all"});
  if(session.inputNames[0]!=="video"||session.outputNames[0]!=="logits")throw Error("Unexpected checkpoint format.");
  const trial=await session.run({video:new ort.Tensor("float32",new Float32Array(25*48*80),[25,1,48,80])});
  if(trial.logits.data.length!==25*CLASSES)throw Error("Checkpoint shape mismatch.");
  return {session,lm:data.lm};
}
async function predict(model,frames){
  if(frames.length<18||frames.length>205)throw Error("Record a short, steady sentence.");
  const buffer=new Float32Array(frames.length*48*80);
  frames.forEach((f,i)=>buffer.set(f,i*48*80));
  const result=await model.session.run({video:new ort.Tensor("float32",buffer,[frames.length,1,48,80])});
  return decode(result.logits.data,frames.length,model.lm);
}
globalThis.HushBrowser={decode,load,predict};
})();
