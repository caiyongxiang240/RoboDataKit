/* The machine events never change. Only manual annotations and verdicts are editable. */
class ReviewBook {
 constructor(data) {
  this.data=data;
  this.run=data.review.run_id;
  this.auto=new Map(data.review.events.map(e=>[e.id,e]));
  this.manual=new Map();
  this.decisions=new Map();
  this.byFrame=new Map(data.frames.map((f,i)=>[f,i]));
  this.key='robodatakit.review/1/'+this.run;
 }
 events(){
  return [...this.auto.values(),...this.manual.values()].sort((a,b)=>
   a.slot-b.slot || a.end_slot-b.end_slot || a.rule.localeCompare(b.rule));
 }
 decision(e){return this.decisions.get(e.id) || {status:'pending',note:'',updated_at:null}}
 set(e,patch){
  this.decisions.set(e.id,{...this.decision(e),...patch,updated_at:new Date().toISOString()});
 }
 add(frame,end,axis){
  const d=this.data,slot=this.byFrame.get(frame),end_slot=this.byFrame.get(end);
  if(slot===undefined||end_slot===undefined||end_slot<slot||
     !Number.isInteger(axis)||axis<0||axis>=d.axes.length)throw Error('手动标记的范围或关节无效');
  const id=this.run+':'+d.episode+':'+frame+':'+end+':manual:'+axis;
  if(this.manual.has(id))return this.manual.get(id);
  const e={id,rule:'manual',episode:d.episode,frame,end_frame:end,slot,end_slot,
   start_s:d.times[slot],end_s:d.times[end_slot],axes:[axis],axis_names:[d.axes[axis]],values:[],limits:[]};
  this.manual.set(id,e);
  this.set(e,{});
  return e;
 }
 remove(e){
  if(!this.manual.delete(e.id))throw Error('只能删除手动标记');
  this.decisions.delete(e.id);
 }
 snapshot(){
  return {schema:'robodatakit.review/1',run_id:this.run,episode:this.data.episode,
   config:this.data.review.config,exported_at:new Date().toISOString(),
   events:this.events().map(e=>({...e,review:this.decision(e)}))};
 }
 static restore(d,doc){
  // Build a new book and validate the entire file before replacing the live book.
  const book=new ReviewBook(d);
  if(doc?.schema!=='robodatakit.review/1'||doc.run_id!==book.run||doc.episode!==d.episode)
   throw Error('文件版本、轨迹或检测配置不匹配');
  if(!Array.isArray(doc.events))throw Error('缺少审核事件');
  for(const r of doc.events){
   if(!r||book.decisions.has(r.id))throw Error('事件缺失或重复');
   const e=r.rule==='manual'?book.add(r.frame,r.end_frame,r.axes?.[0]):book.auto.get(r.id);
   if(!e||e.id!==r.id||e.episode!==r.episode||e.frame!==r.frame||e.end_frame!==r.end_frame||
      e.rule!==r.rule||JSON.stringify(e.axes)!==JSON.stringify(r.axes))
    throw Error('候选事件与当前数据不符');
   const v=r.review;
   if(!v||!['pending','confirmed','dismissed','uncertain'].includes(v.status)||
      typeof v.note!=='string'||v.note.length>2000||
      (v.updated_at!==null&&(typeof v.updated_at!=='string'||!Number.isFinite(Date.parse(v.updated_at)))))
    throw Error('审核状态、时间或备注无效');
   book.decisions.set(e.id,{status:v.status,note:v.note,updated_at:v.updated_at});
  }
  if([...book.auto.keys()].some(key=>!book.decisions.has(key)))throw Error('文件缺少当前轨迹的候选事件');
  return book;
 }
}
