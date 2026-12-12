import {pipeline,env} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
env.allowLocalModels=false;env.backends.onnx.wasm.numThreads=1;
let pipe,key,busy=false;
self.onmessage=async({data:{pcm,lang}})=>{if(busy)return;busy=true;try{
const kur=lang==='ckb-IQ',model=kur?'asounimelb/whisper-base-ckb-onnx':'onnx-community/whisper-base';
if(key!==model){await pipe?.dispose();pipe=null;key=null;}
if(!pipe){pipe=await pipeline('automatic-speech-recognition',model,{device:'wasm',dtype:kur?{encoder_model:'fp32',decoder_model_merged:'q8'}:'q8',progress_callback:p=>{if(p.status==='progress')self.postMessage({type:'progress',text:'AI: داگرتنی بەشی مۆدێل '+Math.round(p.progress)+'%',percent:p.progress})}});key=model;}
self.postMessage({type:'progress',text:'AI: دەنگ دەگۆڕدرێت بۆ نووسین...'});
const out=await pipe(pcm,{language:kur?'en':lang.split('-')[0],task:'transcribe',chunk_length_s:kur?12:25,stride_length_s:kur?2:4,no_repeat_ngram_size:3});
const text=out.text.trim();if(!text)throw Error('هیچ نووسینێک نەدۆزرایەوە');
const words=text.split(/\s+/);if(words.length>8&&new Set(words).size<=2)throw Error('نووسین دووبارە بووەتەوە؛ تکایە دووبارە تاقی بکەرەوە');
self.postMessage({type:'done',text});
}catch(e){self.postMessage({type:'error',text:String(e.message||e)})}finally{busy=false}};
