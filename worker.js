// 화면이 멈추지 않도록 AI 계산만 따로 맡는 파일입니다. 사진 한 장을 특징값(숫자 768개)으로 바꿉니다.
import {SiglipVisionModel,Tensor} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';
const ID='onnx-community/siglip2-base-patch32-256-ONNX', SIZE=256;
const base={revision:'7efccb86b5b6601bfe9e14326e1c11b40b68d44c',dtype:'q4',progress_callback:p=>{if(p.status==='progress'&&p.file?.includes('onnx'))postMessage({type:'progress',loaded:p.loaded,total:p.total})}};
let model;
async function run(rgba){
  const n=SIZE*SIZE,px=new Float32Array(n*3);
  for(let i=0;i<n;i++)for(let c=0;c<3;c++)px[c*n+i]=rgba[i*4+c]/127.5-1;
  const out=(await model({pixel_values:new Tensor('float32',px,[1,3,SIZE,SIZE])})).pooler_output.data;
  const len=Math.hypot(...out);
  if(!(len>0)) throw new Error('bad output');
  return Float32Array.from(out,v=>v/len);
}
async function load(device){
  model=await SiglipVisionModel.from_pretrained(ID,{...base,device});
  await run(new Uint8ClampedArray(SIZE*SIZE*4).fill(128));
  return device;
}
const ready=(async()=>{
  // 그래픽 가속(WebGPU)이 되면 쓰고, 안 되면 일반 방식으로 돌립니다.
  if(navigator.gpu&&await navigator.gpu.requestAdapter().catch(()=>null)){
    try{return await load('webgpu')}catch(e){console.warn('WebGPU unavailable',e)}
  }
  return load('wasm');
})();
ready.then(device=>postMessage({type:'ready',device}),e=>postMessage({type:'failed',error:String(e)}));
let queue=ready;
onmessage=({data:{id,rgba}})=>{
  queue=queue.then(()=>run(rgba)).then(f=>postMessage({type:'result',id,feature:f},[f.buffer]),e=>postMessage({type:'result',id,error:String(e)}));
};
