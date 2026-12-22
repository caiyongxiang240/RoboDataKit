/* Review controller. Integrates through the playback and rendering hooks in player.html. */
(() => {
 const types={
  joint_speed:['速度超限','#84b6ff','v','max_speed'],
  joint_acceleration:['加速度超限','#ffb477','a','max_acceleration'],
  action_jump:['动作突跳','#d2abff','du','max_action_step'],
  stationary_segment:['静止片段','#64dec3','q','idle_range'],
  manual:['手动标记','#ffcbe2','q',null]
 };
 const states={pending:['待审核','#b9c6d6'],confirmed:['确认异常','#ff9890'],
  dismissed:['误报','#66dfbe'],uncertain:['存疑','#ffcd87']};
 const cfg=d.review.config;
 let book=new ReviewBook(d), selected=null,events=[], visible=[], actionAxis=0, range=null, clipEnd=null;
 let cacheBlocked=false;
 const state=e=>book.decision(e).status;
 const label=e=>types[e.rule][0];
 const color=e=>types[e.rule][1];
 const time=e=>e.start_s.toFixed(3)+(e.slot===e.end_slot?'':'–'+e.end_s.toFixed(3))+' s';
 const frameText=e=>'F'+e.frame+(e.frame===e.end_frame?'':'–'+e.end_frame);
 const laneX=t=>(t-first)/span*100+'%';
 const message=(text,err=false)=>{id('saveState').textContent=text;id('saveState').classList.toggle('problem',err)};
 function persist(prefix=''){
  try{
   if(cacheBlocked)throw Error();
   localStorage.setItem(book.key,JSON.stringify(book.snapshot()));
   message(prefix+'已缓存本机 · 请导出 JSON 备份');
  }catch(_){message(prefix+'仅保存在当前页面，请导出 JSON 后再关闭。',true)}
 }
 function restoreLocal(){
  try{
   const cached=localStorage.getItem(book.key);
   if(cached){book=ReviewBook.restore(d,JSON.parse(cached));message('已恢复本机审核 · 导出 JSON 可迁移')}
   else message('自动缓存于本机 · 导出 JSON 可迁移');
  }catch(_){cacheBlocked=true;message('本机缓存不可用，请导出 JSON 备份。',true)}
 }
 id('export').onclick=()=>{
  const blob=new Blob([JSON.stringify(book.snapshot(),null,2)],{type:'application/json'});
  const a=document.createElement('a'),url=URL.createObjectURL(blob);
  a.href=url;a.download='review-ep'+d.episode+'-'+book.run.slice(0,10)+'.json';
  a.click();setTimeout(()=>URL.revokeObjectURL(url),1500);
  message('已请求下载 · 请保留 JSON 以便恢复');
 };
 id('load').onclick=()=>{stop();id('infile').click()};
 id('infile').onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  try{
   const incoming=ReviewBook.restore(d,JSON.parse(await file.text()));
   if((book.manual.size||book.events().some(x=>book.decision(x).updated_at))&&
      !confirm('用导入文件替换本页的审核结论和手动标记？尚未导出的编辑会被替换。'))return;
   book=incoming;selected=null;id('filter').value='all';cancelRange();refresh();
   if(events.length)selectEvent(events.find(x=>state(x)==='pending')||events[0]);
   persist('导入成功 · ');
  }catch(err){message('未导入，当前结果保留。'+err.message,true)}
  finally{e.target.value=''}
 };
 // State and command channels can have different dimensions and names.
 const actionPlot=plots.find(p=>p.key==='du');
 const actionSelect=make('select',actionPlot.vp.previousElementSibling);
 actionSelect.id='actionAxis';actionSelect.setAttribute('aria-label','控制指令通道');
 actionPlot.val.before(actionSelect);
 d.action_axes.forEach((n,i)=>{make('option',actionSelect,'',n).value=i});
 actionSelect.onchange=()=>{actionAxis=+actionSelect.value;draw(actionPlot);highlightAxis()};
 const channel=p=>p.key==='du'?actionAxis:axis;
 hooks.channel=channel;
 function linked(list,name){return list.indexOf(name)===list.lastIndexOf(name)?list.indexOf(name):-1}
 function syncAction(){
  const j=linked(d.action_axes,d.axes[axis]);
  if(j>=0){actionAxis=j;actionSelect.value=j}
 }
 hooks.axisChanged=()=>{syncAction();highlightAxis()};
 function chooseChannel(e,j){
  if(e.rule==='action_jump'){
   actionAxis=j;actionSelect.value=j;
   const k=linked(d.axes,d.action_axes[j]);if(k>=0)axis=k;
  }else{axis=j;syncAction()}
  id('axis').value=axis;plots.forEach(draw);highlightAxis();
 }
 function highlightAxis(){
  if(!selected)return;
  const k=selected.rule==='action_jump'?actionAxis:axis;
  id('measure').querySelectorAll('[data-axis]').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.axis===k));
 }
 function applies(e,p){return types[e.rule][2]===p.key&&e.axes.includes(channel(p))}
 // Paint the selected frame or time interval across every trace. Only place a
 // diamond at a measured value in the corresponding channel and signal.
 hooks.decorate=(p,c,{L,R,B,lo,hi,channel:j})=>{
  c.save();c.beginPath();c.rect(L-5,0,R-L+10,B+6);c.clip();
  for(const e of events){
   if(e!==selected&&!(e.end_slot>e.slot&&applies(e,p)))continue;
   const x=p.x(e.start_s),end=p.x(e.end_s);
   c.fillStyle=color(e)+(e===selected?'30':'14');
   c.fillRect(x-1,5,Math.max(3,end-x+2),B-5);
  }
  const rule=Object.keys(types).find(key=>types[key][2]===p.key);
  const s=cfg[types[rule][3]],limit=Array.isArray(s)?s[j]:s;
  if(p.key!=='q'&&Number.isFinite(limit)){
   c.strokeStyle=types[rule][1]+'b0';c.setLineDash([4,3]);
   for(const value of [limit,-limit])if(value>lo&&value<hi){
    c.beginPath();c.moveTo(L,p.y(value));c.lineTo(R,p.y(value));c.stroke();
   }
   c.setLineDash([]);
  }
  for(const e of events){
   if(!applies(e,p)||e.rule==='stationary_segment')continue;
   const value=p.values[e.slot];if(value===null)continue;
   const x=p.x(e.start_s),y=p.y(value),r=e===selected?6:4;
   c.globalAlpha=e===selected||state(e)==='pending'?1:.53;
   c.beginPath();c.moveTo(x,y-r);c.lineTo(x+r,y);c.lineTo(x,y+r);c.lineTo(x-r,y);c.closePath();
   c.fillStyle=color(e);c.fill();c.strokeStyle=e===selected?'#ffffff':'#101620';c.lineWidth=1.4;c.stroke();
  }
  c.restore();
 };
 hooks.pick=(p,x)=>{
  const matches=events.filter(e=>applies(e,p)&&Math.abs(p.x(e.start_s)-x)<=7);
  if(!matches.length)return false;
  matches.sort((a,b)=>Math.abs(p.x(a.start_s)-x)-Math.abs(p.x(b.start_s)-x));
  selectEvent(matches[0]);return true;
 };
 const badges=views.map(v=>make('div',v.canvas.parentElement,'badgeLayer'));
 let needles=[];
 hooks.onFrame=i=>{
  for(const n of needles)n.style.left=laneX(T[i]);
  // Keep the video text about the current frame, independent of inspected item.
  const active=events.filter(e=>e.slot<=i&&i<=e.end_slot);
  for(const layer of badges){
   layer.replaceChildren();
   for(const e of active){
    const chip=make('span',layer,'videoEvent',label(e)+' · '+states[state(e)][0]);
    chip.style.setProperty('--type',color(e));
   }
  }
  id('point').disabled=i!==requested;id('rangeStart').disabled=i!==requested;
 };
 function lanes(){
  needles=[];const root=id('lanes');root.replaceChildren();
  for(const [key,[name,col]] of Object.entries(types)){
   const hits=events.filter(e=>e.rule===key);
   if(key==='manual'&&!hits.length)continue;
   const lane=make('div',root,'lane');lane.style.setProperty('--type',col);
   make('span',lane,'label',name);const rail=make('div',lane,'rail');
   needles.push(make('span',rail,'needle'));
   for(const e of hits){
    const b=make('button',rail,e.slot===e.end_slot?'point':'segment');
    b.style.left=laneX(e.start_s);
    if(e.slot!==e.end_slot)b.style.width=(e.end_s-e.start_s)/span*100+'%';
    b.classList.toggle('selected',e===selected);b.classList.toggle('reviewed',state(e)!=='pending');
    b.dataset.rule=e.rule;b.dataset.frame=e.frame;
    b.title=name+' '+frameText(e)+' · '+time(e)+' · '+states[state(e)][0];
    b.setAttribute('aria-label',b.title);b.onclick=ev=>{
     ev.stopPropagation();
     // Adjacent-frame diamonds may overlap. Resolve pointer hits by time,
     // while keyboard activation always follows the focused button.
     if(!ev.detail||e.slot!==e.end_slot){selectEvent(e);return}
     const box=rail.getBoundingClientRect();
     const t=first+span*(ev.clientX-box.left)/box.width;
     selectEvent(hits.reduce((best,x)=>Math.abs(x.start_s-t)<Math.abs(best.start_s-t)?x:best,e));
    };
   }
   rail.onclick=ev=>{const box=rail.getBoundingClientRect();seek(nearest(first+span*(ev.clientX-box.left)/box.width))};
  }
 }
 const addOption=(key,name)=>{make('option',id('filter'),'',name).value=key};
 addOption('all','全部状态');
 for(const [k,[n]] of Object.entries(states))addOption(k,n);
 id('filter').onchange=()=>{queue();if(visible.length&&!visible.includes(selected))selectEvent(visible[0])};
 function queue(){
  const total=events.length,finished=events.filter(e=>['confirmed','dismissed'].includes(state(e))).length;
  id('count').textContent=total;
  id('done').textContent='已判定 '+finished+' / '+total+' · 存疑 '+events.filter(e=>state(e)==='uncertain').length;
  id('ratio').style.width=(total?100*finished/total:0)+'%';
  const list=id('queue');const pos=list.scrollTop;list.replaceChildren();
  visible=events.filter(e=>id('filter').value==='all'||id('filter').value===state(e));
  if(!visible.length)make('small',list,'','当前筛选下没有事件');
  let currentButton=null;
  for(const e of visible){
   const b=make('button',list,'entry');
   b.dataset.frame=e.frame;b.dataset.rule=e.rule;
   b.style.setProperty('--type',color(e));make('i',b);
   const mid=make('span',b,'',label(e));make('span',mid,'when',frameText(e));
   const [n,col]=states[state(e)];make('span',b,'state',n).style.color=col;
   b.title=time(e)+' · '+e.axis_names.join(', ');
   b.onclick=()=>selectEvent(e);
   if(e===selected){currentButton=b;b.classList.add('active');b.setAttribute('aria-current','true')}
  }
  list.scrollTop=pos;
  if(currentButton){
   const r=currentButton.getBoundingClientRect(), q=list.getBoundingClientRect();
   if(r.bottom>q.bottom-35||r.top<q.top)list.scrollTop+=r.top-q.top-38;
  }
  id('backEvent').disabled=id('nextEvent').disabled=!visible.length;
  id('pending').disabled=!events.some(e=>state(e)==='pending');
 }
 function detail(){
  const e=selected;id('inspector').hidden=!e;id('empty').hidden=!!e;
  if(!e)return;
  const answer=book.decision(e),[n,col]=states[answer.status];
  id('stateTag').textContent=n;id('stateTag').style.color=col;
  id('focusTitle').textContent=label(e)+' · '+frameText(e);
  id('focusTitle').style.color=color(e);
  id('focusTime').textContent=time(e);
  const box=id('measure');box.replaceChildren();
  const idle=e.rule==='stationary_segment',manual=e.rule==='manual';
  if(idle)make('small',box,'','持续 '+(e.end_s-e.start_s).toFixed(3)+' s ≥ '+cfg.idle_seconds+' s · 各轴范围 / 上限');
  else if(manual)make('small',box,'','人工补充 · '+(e.slot===e.end_slot?'单帧':'区间，包含首尾帧'));
  else make('small',box,'',e.rule==='action_jump'?'动作轴 · 有符号变化量 / 绝对上限':'关节 · 有符号测量值 / 绝对上限');
  e.axes.forEach((j,k)=>{
   const b=make('button',box,'axisHit');b.dataset.axis=j;
   make('span',b,'',e.axis_names[k]);
   if(!manual)make('b',b,'',number(e.values[k])+' / '+e.limits[k]);
   b.onclick=()=>chooseChannel(e,j);
  });
  if(idle)make('small',box,'','逐轴速度上限 '+JSON.stringify(cfg.idle_speed));
  id('remove').hidden=!manual;id('resetChoice').disabled=answer.status==='pending';
  for(const button of document.querySelectorAll('[data-choice]')){
   const choice=button.dataset.choice;
   button.style.setProperty('--choice',states[choice][1]);
   button.setAttribute('aria-pressed',choice===answer.status);
  }
  id('note').value=answer.note;
  highlightAxis();
 }
 function refresh(){
  events=book.events();queue();detail();lanes();plots.forEach(draw);hooks.onFrame(index);
 }
 function selectEvent(e){
  if(!e)return;
  selected=e;stop();clipEnd=null;
  if(id('filter').value!=='all'&&id('filter').value!==state(e))id('filter').value='all';
  chooseChannel(e,e.axes[0]);queue();detail();lanes();hooks.onFrame(index);seek(e.slot);
 }
 function cycle(n){
  if(!visible.length)return;
  const k=visible.indexOf(selected);
  selectEvent(visible[k<0?(n>0?0:visible.length-1):(k+n+visible.length)%visible.length]);
 }
 id('backEvent').onclick=()=>cycle(-1);id('nextEvent').onclick=()=>cycle(1);
 id('pending').onclick=()=>{
  const i=events.indexOf(selected);
  selectEvent([...events.slice(i+1),...events.slice(0,i+1)].find(e=>state(e)==='pending'));
 };
 id('locate').onclick=()=>selectEvent(selected);
 hooks.cancelClip=()=>{clipEnd=null};
 hooks.stopAt=t=>{
  if(clipEnd===null||t<T[clipEnd])return false;
  const end=clipEnd;clipEnd=null;stop();show(end);return true;
 };
 id('preview').onclick=()=>{
  if(!selected)return;
  const s=nearest(selected.start_s-.5);
  seek(s);clipEnd=nearest(selected.end_s+.5);
  if(clipEnd===s){clipEnd=null;return}
  toggle();
 };
 function choose(status){
  if(!selected)return;
  book.set(selected,{status});refresh();persist();
 }
 document.querySelectorAll('[data-choice]').forEach(b=>b.onclick=()=>choose(b.dataset.choice));
 id('resetChoice').onclick=()=>choose('pending');
 id('note').oninput=e=>{
  if(!selected)return;
  book.set(selected,{note:e.target.value});persist();
 };
 function cancelRange(){
  range=null;id('rangeStart').textContent='＋ 标记区间';id('cancelRange').hidden=true;
 }
 function annotate(left,right,j){
  if(index!==requested)return;
  const e=book.add(d.frames[Math.min(left,right)],d.frames[Math.max(left,right)],j);
  cancelRange();events=book.events();selectEvent(e);persist();
 }
 id('point').onclick=()=>annotate(index,index,axis);
 id('rangeStart').onclick=()=>{
  if(index!==requested)return;
  if(range){annotate(range.i,index,range.axis);return}
  stop();range={i:index,axis};id('cancelRange').hidden=false;
  id('rangeStart').textContent='结束区间 · 起点 F'+d.frames[index];
 };
 id('cancelRange').onclick=cancelRange;
 id('remove').onclick=()=>{
  if(!selected||selected.rule!=='manual'||!confirm('删除当前手动标记和它的审核记录？'))return;
  book.remove(selected);selected=null;refresh();
  if(events.length)selectEvent(visible[0]||events[0]);
  persist();
 };
 hooks.start=()=>{
  restoreLocal();syncAction();refresh();
  const firstEvent=events.find(e=>state(e)==='pending')||events[0];
  if(firstEvent)selectEvent(firstEvent);else show(0);
 };
 const info=make('details',document.querySelector('main'));info.id='reviewHelp';
 make('summary',info,'','标记说明与检测配置');
 make('div',info,'','菱形表示单帧，色带表示持续区间，彩色虚线为当前通道的绝对上限。点击时间轴或列表定位，回放前后各 0.5 秒。判定和备注始终属于右侧标题所示事件。手动区间以开始时选择的状态轴为准。');
 make('div',info,'','检测候选仅供复核。确认异常或误报计入已判定，存疑留待复核。备注保存在本地，导出 JSON 可跨浏览器恢复，导入会替换本页结果。');
 make('pre',info,'',JSON.stringify(cfg,null,2));
})();
