"use strict";
const $=id=>document.getElementById(id), token=document.querySelector('meta[name=studio]').content;
let lib,version='3.6',training=false,key='',busy=false,timer,rendered='';
const titles={cover:'整曲',preview:'试听',split:'分轨',train:'训练',pipeline:'一键翻唱'};
const tracks={'mix.mp3':'混音 MP3','mix.wav':'混音 WAV','vocal.wav':'翻唱人声','lead.wav':'原主唱','backing.wav':'伴奏'};
const fields=['role','kind','group','folder','source','model','label','steps','diffSteps','styleSteps','limit','start'];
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
function update(){
 if(!lib)return;
 const model=lib.models.find(v=>v.id===$('model').value);
 const labels=version==='3.6'&&model?model.labels:[];
 const prev=$('label').value;
 fill('label',labels.length?[...labels.map(x=>[x,'声线 '+x]),['','基础音色']]:[['','基础音色']]);
 if(!prev&&labels.length&&$('label').dataset.model!==model.id)$('label').value=labels[0];
 $('label').dataset.model=labels.length?model.id:'';
 $('label').disabled=!labels.length;
 $('retrieve').disabled=!training&&!!model?.compact;
 $('retrieve').parentElement.hidden=$('retrieve').disabled;
 $('hint').textContent=labels.length?'可切换同一歌手的不同声线，或选择基础音色。':version==='3.5'?'使用 V3.5 声学模型与浅扩散。':'没有独立声线时，沿用 V3.5 的转换路径。';
 if(version==='4')$('hint').textContent='V4 清晰度优先 · 需要已配置咬字模型和 RVC 解码器的角色。';
 if(!model)$('hint').textContent='请按 README 配置推理包后刷新列表，或选择「训练新角色」。';
 if(model?.compact)$('hint').textContent='精简包仅供基础音色推理，不包含检索库和独立声线。';
 $('new').hidden=!training;$('old').hidden=training;
 $('newVoice').classList.toggle('active',training);$('existing').classList.toggle('active',!training);
 $('groupBox').hidden=version==='3.5'||$('kind').value==='speech';
 const hasStyle=training?!$('groupBox').hidden&&$('group').value!=='none':!!$('label').value;
 $('styleControls').hidden=!hasStyle;$('styleSteps').disabled=!training||!hasStyle;
 $('previewRow').hidden=training;
 $('launch').textContent=training?'一键训练并翻唱':'生成完整翻唱';
 $('songName').textContent=file($('source').value)||'选择歌曲';
 $('summary').textContent=['V'+version,training?$('role').value||'新角色':model?.name||'未选择模型',training?'训练后翻唱':$('label').selectedOptions[0]?.text].join('  ·  ');
 document.querySelectorAll('[data-v]').forEach(b=>b.classList.toggle('active',b.dataset.v===version));
}
async function refresh(){
 lib=await api('catalog');
 fill('model',lib.models.map(m=>[m.id,m.name]));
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
 const voice=lib.models.find(m=>m.id===(data.trained?data.key:cfg.model));
 const label=cfg.label||(data.trained?voice?.labels[0]:'')||'';
 $('take').textContent=[titles[cfg.action],file(cfg.source||''),'V'+cfg.version,voice?.name,label].filter(Boolean).join(' · ');
 $('reuse').onclick=()=>{
  training=false;version=cfg.version;
  if(voice)$('model').value=voice.id;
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
  if(d.trained&&wasBusy){
   training=false;$('model').value=id;update();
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
 for(const id of fields)cfg[id]=$(id).value.trim().replace(/^"|"$/g,'');
 for(const id of ['expand','repair','separate'])cfg[id]=$(id).checked;
 setBusy(true);
 try{
  const d=await api('start',cfg);$('logs').open=true;
  await watch(d.key);
 }catch(e){setBusy(false);error(e)}
}
for(const b of document.querySelectorAll('[data-v]'))b.onclick=()=>{version=b.dataset.v;if(version==='4'){training=false;if(lib.models.some(m=>m.id==='rin'))$('model').value='rin'}update()};
for(const b of document.querySelectorAll('[data-action]'))b.onclick=()=>launch(b.dataset.action);
$('launch').onclick=()=>launch(training?'pipeline':'cover');
$('stop').onclick=()=>api('stop',{key}).catch(error);
$('open').onclick=()=>api('open',{key}).catch(error);
$('track').onchange=playTrack;
$('history').onchange=()=>{if($('history').value)watch($('history').value)};
$('newVoice').onclick=()=>{training=true;if(version==='4')version='3.6';update()};$('existing').onclick=()=>{training=false;update()};
for(const id of ['kind','group','model','label','role'])$(id).oninput=update;
$('songs').onchange=()=>{$('source').value=$('songs').value;update()};
$('source').oninput=()=>{$('songs').value='';update()};
$('refresh').onclick=()=>refresh().catch(error);
$('reset').onclick=()=>{for(const [,id,,,,,v] of sliders){$(id).value=v;$(id).oninput()}$('repair').checked=true};
for(const [id,kind,target] of [['pickSong','song','source'],['pickFolder','folder','folder']]){
 $(id).onclick=async()=>{
  $(id).disabled=true;
  try{const {path}=await api('pick',{kind});if(path){$(target).value=path;if(kind==='song')$('source').oninput();else if(!$('role').value)$('role').value=file(path);update()}}
  catch(e){error(e)}finally{$(id).disabled=false}
 };
}
refresh().then(()=>{const id=lib.active||lib.jobs[0]?.id;if(id)watch(id)}).catch(error);
