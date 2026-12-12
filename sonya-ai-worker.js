import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
env.allowLocalModels=false;
env.backends.onnx.wasm.numThreads=1;
let pipe;
self.onmessage=async({data:{pcm,lang}})=>{try{
const kur=lang==='ckb-IQ';
if(!pipe)pipe=await pipeline('automatic-speech-recognition',kur?'asounimelb/whisper-base-ckb-onnx':'onnx-community/whisper-tiny',{device:'wasm',dtype:kur?{encoder_model:'fp32',decoder_model_merged:'q8'}:'q8',progress_callback:p=>{if(p.status==='progress')self.postMessage({type:'progress',text:'AI: '+p.file+' '+Math.round(p.progress)+'%'})}});
self.postMessage({type:'progress',text:'AI: دەنگ دەگۆڕدرێت بۆ نووسین...'});
const out=await pipe(pcm,{language:kur?'en':lang.split('-')[0],task:'transcribe',chunk_length_s:30,stride_length_s:5});
self.postMessage({type:'done',text:out.text.trim()});
}catch(e){self.postMessage({type:'error',text:String(e.message||e)})}};
