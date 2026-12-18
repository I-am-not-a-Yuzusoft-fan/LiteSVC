"use strict";
const $=id=>document.getElementById(id), token=document.querySelector('meta[name=studio]').content;
let lib,version='6',training=false,key='',busy=false,timer,rendered='';
const titles={cover:'整曲',preview:'试听',split:'分轨',train:'训练',pipeline:'一键翻唱'};
const tracks={'mix.mp3':'混音 MP3','mix.wav':'混音 WAV','vocal.wav':'翻唱人声','lead.wav':'原主唱','backing.wav':'伴奏'};
const fields=['lyrics','role','kind','group','folder','source','model','label','steps','diffSteps','styleSteps','limit','start'];
const sliders=[
 ['primary','shift','整体移调',-12,12,1,0,' 半音'],
 ['primary','retrieve','音色检索强度',0,1,.01,1,''],
 ['primary','vocal','翻唱人声',-24,12,.5,0,' dB'],
 ['primary','backing','伴奏音量',-60,12,.5,0,' dB'],
 ['extra','iterations','浅扩散步数',1,32,1,8,''],
 ['extra','strength','浅扩散强度',0,1,.01,.65,''],
 ['styleControls','pitch','颤音调制',0,1,.01,1,''],
 ['styleControls','energy','力度变化',0,1,.01,1,''],
 ['styleControls','timbre','声线特征',0,1,.01,1,'']
];
for(const [box,id,text,min,max,step,value,unit] of sliders){
 const label=document.createElement('label'),out=document.createElement('output'),input=document.createElement('input');
 Object.assign(input,{id,type:'range',min,max,step,value});
 input.oninput=()=>out.textContent=input.value+unit;
 label.append(out,text,input);$(box).append(label);fields.push(id);input.oninput();
}
for(let n=0;n<66;n++){
 let bar=document.createElement('b');
 bar.style.setProperty('--h',8+Math.abs(Math.sin(n*.21)*Math.cos(n*1.87))*58+Math.abs(Math.sin(n*.65))*14+'%');
 bar.style.setProperty('--d',-n*.11+'s');$('wave').append(bar);
}
const file=p=>p.split(/[\\/]/).pop();
async function api(cmd,data={}){
 const res=await fetch('/api',{method:'POST',headers:{'Content-Type':'application/json','X-Studio':token},body:JSON.stringify({cmd,...data})});
 if(res.status===403)throw Error('服务已重启，请刷新页面');
 const obj=await res.json();
 if(!res.ok)throw Error(obj.error);return obj;
}
function error(e){$('message').textContent=e.message}
function fill(id,items){
 const node=$(id),value=node.value;
 node.replaceChildren(...items.map(([key,name])=>new Option(name,key)));
 if(items.some(i=>i[0]===value))node.value=value;
}
function fillModels(){
 fill('model',lib.models.filter(m=>version==='6'?m.v6:!m.only6).map(m=>[m.id,m.name]));
}
function settings(){
 return {...lib.v6Settings,...lib.v6Extra};
}
function initTraining(){
 const box=$('trainFields');
 if(box.childElementCount)return;
 for(const [id,[title,min,max,value]] of Object.entries(settings())){
  const label=document.createElement('label'),input=document.createElement('input');
  Object.assign(input,{id,type:'number',min,max,step:Number.isInteger(value)?1:'any',value,required:true});
  label.append(title,input);(id in lib.v6Extra?$('v6Fields'):box).append(label);
 }
}
$('resetV6').onclick=()=>{for(const [id,spec] of Object.entries(settings()))$(id).value=spec[3]};
$('sidecars').onchange=()=>{$('whisperOption').hidden=!$('sidecars').checked};
$('cleanLrc').onchange=()=>{$('syncLyrics').disabled=!$('cleanLrc').checked};
function updateLyrics(){
 const path=$('lyrics').value.trim().replace(/^"|"$/g,'');
 const lrc=path?/\.lrc$/i.test(path):$('coverSidecar').checked;
 $('coverOptions').hidden=!$('coverAlign').checked;
 $('coverSidecar').disabled=$('coverAuto').disabled=!!path;
 $('coverClean').disabled=!lrc;
 $('coverSync').disabled=!lrc||!$('coverClean').checked;
 $('coverHint').textContent=path?(lrc?'仅使用指定的 LRC，不会自动换用其他歌词。':'TXT 和 LAB 直接对齐。带时间的 LAB 使用指定边界。'):
  ($('coverSidecar').checked?'同名 LRC 明显错配时，校时会查找同目录其他歌词。':'')+($('coverAuto').checked?'自动转写仅写入任务目录。':'未找到歌词时由模型预测音素。');
}
for(const id of ['lyrics','coverAlign','coverSidecar','coverClean','coverAuto','coverSync'])$(id).oninput=updateLyrics;
function update(){
 updateLyrics();
 $('cleanLrc').onchange();
 $('sidecars').onchange();
 if(!lib)return;
 const model=lib.models.find(v=>v.id===$('model').value);
 const modern=version!=='3.6';
 $('extra').hidden=modern;
 $('v6Train').hidden=$('lyricsBox').hidden=version!=='6';
 $('trainControls').hidden=!modern;
 $('legacySteps').hidden=$('expand').parentElement.hidden=$('label').parentElement.hidden=modern;
 $('baseHint').textContent=lib.models.some(m=>m.trainable)?'共享 Rin 解码器 · 至少 4 段有效录音，每段 1.8 秒以上。自动留出验证集，另存新角色。':'缺少训练依赖，请检查 Rin 解码器、Whisper、RMVPE、ContentVec 和日语 CTC。';
 const labels=version==='3.6'&&model?model.labels:[];
 const prev=$('label').value;
 fill('label',labels.length?[...labels.map(x=>[x,'声线 '+x]),['','基础音色']]:[['','基础音色']]);
 if(!prev&&labels.length&&$('label').dataset.model!==model.id)$('label').value=labels[0];
 $('label').dataset.model=labels.length?model.id:'';
 $('label').disabled=!labels.length;
 $('retrieve').disabled=!training&&!!model?.compact;
 $('retrieve').parentElement.hidden=$('retrieve').disabled;
 $('hint').textContent=labels.length?'可切换同一歌手的不同声线，或选择基础音色。':'没有独立声线时，使用基础音色。';
 if(version==='6')$('hint').textContent='V6 · 多候选主旋律追踪、音高与能量建模，可选歌词强制音素对齐。';
 if(!model)$('hint').textContent='请按 README 配置推理包后刷新列表，或选择「训练新角色」。';
 if(model?.compact)$('hint').textContent='精简包仅供基础音色推理，不包含检索库和独立声线。';
 $('new').hidden=!training;$('old').hidden=training;
 $('newVoice').classList.toggle('active',training);$('existing').classList.toggle('active',!training);
 $('groupBox').hidden=modern||$('kind').value==='speech';
 const hasStyle=training?!$('groupBox').hidden&&$('group').value!=='none':!!$('label').value;
 $('styleControls').hidden=!hasStyle;$('styleSteps').disabled=!training||!hasStyle;
 $('previewRow').hidden=training;
 $('launch').textContent=training?'一键训练并翻唱':'生成完整翻唱';
 $('songName').textContent=file($('source').value)||'选择歌曲';
 $('summary').textContent=['V'+version,training?$('role').value||'新角色':model?.name||'未选择模型',training?'训练后翻唱':modern?'双编码器':$('label').selectedOptions[0]?.text].join('  ·  ');
 document.querySelectorAll('[data-v]').forEach(b=>b.classList.toggle('active',b.dataset.v===version));
}
async function refresh(){
 lib=await api('catalog');
 fillModels();initTraining();
 fill('songs',[...lib.songs.map(p=>[p,file(p)]),['','自选本机文件']]);
 if(!$('source').value)$('source').value=lib.songs[0]||'';
 $('songs').value=lib.songs.includes($('source').value)?$('source').value:'';
 fill('folders',lib.folders.map(p=>[p,file(p)]));
 fill('history',[['','选择最近的任务'],...lib.jobs.map(j=>[j.id,j.id.slice(4,15)+' · '+titles[j.action]+' · '+j.title])]);
 if(key)$('history').value=key;
 update();
}
function setBusy(on){
 busy=on;
 for(const b of document.querySelectorAll('[data-action],#launch,#history'))b.disabled=on;
 $('stop').hidden=!on;$('wave').classList.toggle('busy',on);
}
function playTrack(){
 const value=$('track').value;
 if(value)$('player').src='/audio/'+token+'/'+key+'/'+value;
}
function output(data){
 $('output').hidden=false;
 $('path').textContent=data.path;
 const cfg=data.config;
 const summaries=data.lyric_summary||[];
 $('lyricSummary').hidden=!summaries.length;
 $('lyricSummary').replaceChildren(...summaries.map(text=>{const p=document.createElement('p');p.textContent=text;return p}));
 const voice=lib.models.find(m=>m.id===(data.trained?data.key:cfg.model));
 const label=cfg.label||(data.trained?voice?.labels[0]:'')||'';
 $('take').textContent=[titles[cfg.action],file(cfg.source||''),'V'+cfg.version,voice?.name,label].filter(Boolean).join(' · ');
 $('reuse').onclick=()=>{
  if(!['3.6','6'].includes(cfg.version))return alert('旧版本已停用，请选择 V3.6 或 V6 和兼容角色重新创建任务。');
  training=false;version=cfg.version;
  fillModels();
  $('lyrics').value=cfg.cover_sidecar?'':cfg.lyrics||'';
  $('coverAlign').checked=!!(cfg.cover_align||cfg.lyrics||cfg.cover_auto);
  $('coverSidecar').checked=!!cfg.cover_sidecar;
  $('coverClean').checked=cfg.cover_clean??true;
  $('coverSync').checked=cfg.cover_sync??true;
  $('coverAuto').checked=!!cfg.cover_auto;
  $('sidecars').checked=!!cfg.sidecars;
  $('autoLyrics').checked=false;
  $('syncLyrics').checked=cfg.sync_lyrics??true;
  $('cleanLrc').checked=cfg.clean_lrc??true;
  if(cfg.v6_settings){
   for(const [id,value] of Object.entries(cfg.v6_settings))if(id in settings())$(id).value=value;
   for(const id of ['role','folder','kind','limit'])$(id).value=cfg[id];
  }
  if(voice&&(version==='6'?voice.v6:!voice.only6))$('model').value=voice.id;
  else $('model').value='';
  if(cfg.source){$('source').value=cfg.source;$('songs').value=lib.songs.includes(cfg.source)?cfg.source:''}
  for(const [,id] of sliders){$(id).value=cfg[id];$(id).oninput()}
  for(const id of ['repair','separate'])$(id).checked=cfg[id];
  $('start').value=cfg.start;
  update();if(voice){$('label').value=label;update()}
  window.scrollTo({top:0,behavior:'smooth'});
 };
 const list=data.results;
 $('track').hidden=$('player').hidden=!list.length;
 fill('track',list.map(f=>[f,tracks[f]]));playTrack();
 $('links').replaceChildren(...list.map(f=>{
  const a=document.createElement('a');a.href='/audio/'+token+'/'+key+'/'+f;
  a.textContent=tracks[f];a.download=key+'-'+f;return a;
 }));
}
async function watch(id){
 clearTimeout(timer);
 if(key!==id){
  $('player').pause();$('output').hidden=true;$('message').textContent='';key=id;
 }
 try{
  const d=await api('status',{key:id});if(id!==key)return;
  const wasBusy=busy;setBusy(d.active);
  $('status').textContent=d.status;$('log').textContent=d.log||'正在启动…';$('log').scrollTop=$('log').scrollHeight;
  if(d.active){$('logs').open=true;timer=setTimeout(()=>watch(id),1600);return}
  if(wasBusy)await refresh();
  if(d.trained&&wasBusy&&['6','3.6'].includes(d.config.version)){
   training=false;version=d.config.version;fillModels();$('model').value=id;update();
  }
  $('history').value=id;
  if(d.status==='失败')error(Error(d.log.trim().split('\n').pop()||'任务失败，请查看日志'));
  if(rendered!==id||$('output').hidden){output(d);rendered=id}
 }catch(e){error(e);if(busy)timer=setTimeout(()=>watch(id),3500)}
}
async function launch(action){
 if(busy)return;
 $('message').textContent='';
 const cfg={action,version};
 for(const id of fields){
  if(['steps','diffSteps','styleSteps'].includes(id)&&(version!=='3.6'||!training))continue;
  if(id==='limit'&&!training)continue;
  cfg[id]=$(id).value.trim().replace(/^"|"$/g,'');
 }
 if(version==='6'&&['preview','cover','pipeline'].includes(action)){
  cfg.cover_align=$('coverAlign').checked;
  cfg.cover_sidecar=$('coverSidecar').checked;
  cfg.cover_clean=$('coverClean').checked;
  cfg.cover_sync=$('coverSync').checked;
  cfg.cover_auto=$('coverAuto').checked;
 }
 if(version!=='3.6'&&['train','pipeline'].includes(action)){
  cfg.sidecars=$('sidecars').checked;
  cfg.clean_lrc=cfg.sidecars&&$('cleanLrc').checked;
  cfg.sync_lyrics=cfg.clean_lrc&&$('syncLyrics').checked;
  cfg.auto_lyrics=cfg.sidecars&&$('autoLyrics').checked;
  for(const id of Object.keys(settings())){
   if(!$(id).checkValidity()){if($(id).closest('details'))$(id).closest('details').open=true;$(id).reportValidity();return}
   cfg[id]=$(id).value;
  }
 }
 for(const id of ['expand','repair','separate'])cfg[id]=$(id).checked;
 setBusy(true);
 try{
  const d=await api('start',cfg);$('logs').open=true;
  await watch(d.key);
 }catch(e){setBusy(false);error(e)}
}
for(const b of document.querySelectorAll('[data-v]'))b.onclick=()=>{version=b.dataset.v;fillModels();update()};
for(const b of document.querySelectorAll('[data-action]'))b.onclick=()=>launch(b.dataset.action);
$('launch').onclick=()=>launch(training?'pipeline':'cover');
$('stop').onclick=()=>api('stop',{key}).catch(error);
$('open').onclick=()=>api('open',{key}).catch(error);
$('track').onchange=playTrack;
$('history').onchange=()=>{if($('history').value)watch($('history').value)};
$('newVoice').onclick=()=>{training=true;update()};$('existing').onclick=()=>{training=false;update()};
for(const id of ['kind','group','model','label','role'])$(id).oninput=update;
$('songs').onchange=()=>{$('lyrics').value='';$('source').value=$('songs').value;update()};
$('source').oninput=()=>{$('lyrics').value='';$('songs').value='';update()};
$('refresh').onclick=()=>refresh().catch(error);
$('reset').onclick=()=>{for(const [,id,,,,,v] of sliders){$(id).value=v;$(id).oninput()}$('repair').checked=true};
for(const [id,kind,target] of [['pickSong','song','source'],['pickFolder','folder','folder'],['pickLyrics','lyrics','lyrics']]){
 $(id).onclick=async()=>{
  $(id).disabled=true;
  try{const {path}=await api('pick',{kind});if(path){$(target).value=path;if(kind==='song')$('source').oninput();else if(kind==='folder'&&!$('role').value)$('role').value=file(path);update()}}
  catch(e){error(e)}finally{$(id).disabled=false}
 };
}
refresh().then(()=>{const id=lib.active||lib.jobs[0]?.id;if(id)watch(id)}).catch(error);
