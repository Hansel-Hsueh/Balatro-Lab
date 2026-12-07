'use strict';
const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="lab-token"]').content;
const stakes = ['白','红','绿','黑','蓝','紫','橙','金'];
const hues = ['#e0e4d7','#d7756b','#7cb68a','#55615b','#7caeda','#ad89ce','#dfa267','#d7bf72'];
const coords = [[0,0],[0,2],[1,2],[2,2],[3,2],[0,3],[3,0],[6,2],[3,3],[1,3],[3,4],[4,3],[2,4],[4,2],[2,3]];
const pageNames = {overview:'训练总览',experiment:'训练实验',replay:'对局回放',bc:'行动克隆',fixed:'固定种子 RL'};
const isPretrain = p => p==='bc'||p==='fixed';
const rlKeys=['gamma','entropy_coef','step_cap','sample_steps'];
const trainingFields={rate:'rate',gamma:'gamma',entropy_coef:'entropy_coef',step_cap:'step_cap',sample_steps:'sample_steps',count:'batch-size',opening_samples:'opening-samples'};
const validationFields={every:'every',size:'size'};
const groupNames={model:'模型结构',training:'训练参数',reward:'奖励配方',validation:'固定验证设置'};
const dirtyGroups=new Set();
const legacyPretrainSpec={layers:3,heads:4,width:64};
const factoryReward={win_total:1,chip_share:.25,loss_discard_penalty:0,ante_rewards:Array.from({length:8},(_,i)=>i?[0,0,0]:[.1,.2,.7])};
const rewardKinds=['小盲','大盲','Boss'];
const rewardRows=Array.from({length:8},(_,i)=>rewardKinds.map((_,j)=>`ante-reward-${i+1}-${j}`));
let threadsDirty=false, threadsBusy=false;
let state, page='overview', detailDeck, exp, expKey='', selectionFilled=false, expBusy=false;
let liveStatus=null,liveSeq=0,plotKey='',workerNotice='',firstExperiment=true;
const put=(id,value)=>{if($(id).textContent!==value)$(id).textContent=value};
let frames=[], playTimer=0, replayVersion=0, simTimer=0, lastSnapshot='', requestVersion=0;
const fmt = x => x==null?'—':Number(x).toLocaleString('zh-CN');
const deck = id => state?.decks.find(d=>d.id===id);
const titleOf = (back,stake) => (deck(back)?.name||back)+' · '+stakes[stake-1]+'注';
const shortDate = iso => (iso||'').slice(5,16).replace('T',' ');
const el=(tag,cls,txt)=>{const x=document.createElement(tag);if(cls)x.className=cls;if(txt!==undefined)x.textContent=txt;return x};
function msg(s){$('notice').textContent=s;$('notice').hidden=!s}
async function api(path,obj){
  const options=obj?{method:'POST',headers:{'Content-Type':'application/json','X-Lab-Token':token},body:JSON.stringify(obj)}:{};
  const r=await fetch(path,options);
  if(!r.ok){let v;try{v=await r.json()}catch{}throw new Error(v?.error||'服务未响应（'+r.status+'）')}
  return r.json();
}
function bind(id,fn){$(id).addEventListener('click',async()=>{try{await fn()}catch(e){msg(e.message)}})}
function backSprite(id){
  const i=state.decks.findIndex(d=>d.id===id);const [x,y]=coords[Math.max(0,i)];const s=el('span','back');
  s.setAttribute('aria-hidden','true');s.style.backgroundPosition=(100*x/6)+'% '+(100*y/4)+'%';return s;
}
function go(p){
  if(!Object.hasOwn(pageNames,p))p='experiment';
  const previousPage=page,fromPretrain=isPretrain(previousPage);page=p;
  document.querySelectorAll('.page').forEach(x=>x.hidden=x.id!==p);
  document.querySelectorAll('.nav').forEach(b=>{b.classList.toggle('current',b.dataset.page===p);if(b.dataset.page===p)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current')});
  $('page-title').textContent=$('crumb').textContent=pageNames[p];
  stopNative();stopSim();if(location.hash!=='#'+p)history.replaceState(null,'','#'+p);
  $('manual').hidden=isPretrain(p);
  if(isPretrain(p)){
    clearTimeout(pollTimer);
    if(p==='bc'&&previousPage!==p){
      ++pretrainRev;pretrainViews.bc.data=null;pretrainViews.bc.requestError='';renderPretrain(p);
    }
    wakePretrain();
    return;
  }
  if(fromPretrain){clearTimeout(pretrainTimer);lastSnapshot='';poll()}
  if(p==='experiment'&&state){wakeLive()}
  if(p==='experiment'&&state)refreshExp().catch(e=>msg(e.message));
  if(p==='replay'&&state&&!frames.length)loadReplay().catch(e=>msg(e.message));
}
function matrix(){
  const tb=$('matrix');tb.replaceChildren();
  const mode=$('deck-filter').value;
  for(const d of state.decks){
    if((mode==='gold'&&!d.wins[7])||(mode==='open'&&d.wins[7]))continue;
    const row=el('tr'), name=el('td'),btn=el('button','deck-name');
    btn.append(backSprite(d.id),el('span','',d.name));btn.onclick=()=>showDetail(d.id);
    name.append(btn);row.append(name);
    d.wins.forEach((w,i)=>{const cell=el('td'),dot=el('span','chip s'+(i+1)+(w?' on':''));
      dot.style.setProperty('--chip',hues[i]);const t=stakes[i]+'注 · '+(w?fmt(w)+' 胜':'待通关');
      dot.title=t;dot.setAttribute('role','img');dot.setAttribute('aria-label',t);cell.append(dot);row.append(cell)});
    tb.append(row);
  }
}
function showDetail(id){
  const d=deck(id);detailDeck=id;$('detail-title').textContent=d.name+'牌组';
  const box=$('detail-data');box.replaceChildren();
  const high=d.wins.reduce((v,w,i)=>w?i:v,-1);
  box.append(el('p','footnote','最高胜注 '+(high<0?'尚无':stakes[high]+'注')+'　·　累计 '+fmt(d.wins.reduce((a,b)=>a+b,0))+' 胜'),el('h3','','最近正式验收'));
  if(!d.gates.length)box.append(el('p','empty','暂无正式考卷'));
  for(const g of d.gates.slice(-6).reverse()){
    const r=el('div','detail-row');r.append(el('span','',stakes[g.stake-1]+'注'),el('small','',shortDate(g.date)),el('b','',g.wins+'/40'+(g.wins>=24?' · 通过':'')));box.append(r);
  }
  $('detail').showModal();
}
function renderState(){
  $('earned').textContent=state.achievements;$('total').textContent=state.total;
  $('bar').style.width=100*state.achievements/state.total+'%';
  const names={BAL_30:'Completionist+',BAL_31:'Completionist++'};
  $('remaining').textContent=state.missing.length?'尚缺 '+state.missing.map(x=>names[x]||x).join('、'):'已解锁全部 Steam 成就';
  for(const k of ['wins','gold','stickers'])$(k).textContent=fmt(state[k]);
  const blueDone=state.decks.filter(d=>d.wins[4]>0).length;
  const purpleDone=state.decks.filter(d=>d.wins[5]>0).length;
  const targetStake=blueDone<state.decks.length?5:6;
  const steps=state.decks.filter(d=>!d.wins[targetStake-1]).reduce((sum,d)=>sum+Math.max(0,targetStake-d.wins.reduce((n,v,i)=>v?i+1:n,0)),0);
  $('min-clears').textContent=targetStake===5
    ?'优先全蓝注 '+blueDone+'/15 · 还差 '+steps+' 次逐注首胜 · 之后全紫注'
    :'蓝注 '+blueDone+'/15 · 紫注 '+purpleDone+'/15 · '+(steps?'还差 '+steps+' 次逐注首胜':'全牌组紫注已通关');
  $('stamp').textContent='最近核验　'+state.verified.slice(0,19).replace('T',' ')+'　·　存档 0'+state.slot;
  const count=state.lanes.filter(l=>l.alive).length;
  if(!isPretrain(page)&&(page!=='experiment'||!liveStatus))$('live').replaceChildren(el('i'),document.createTextNode(state.paused?'原生挑战已暂停':count?'训练中':state.watching?'监控中':'待机'));
  $('lane-count').textContent=count+' / '+state.lanes.length+' 已启动';
  $('lanes').replaceChildren(...state.lanes.map(l=>{const r=el('div','lane'),s=el('span');
    s.append(el('i','small-dot'+(l.alive?' filled':'')),document.createTextNode(l.title));
    const target=l.deck?deck(l.deck)?.name:l.command.includes('gold')?'方格金注':l.command.includes('purple')?'等离子紫注':'运行中';
    r.append(s,el('em','',l.detail?(l.alive?l.detail:(l.command.length?'已停止 · ':'')+l.detail):(l.alive?(l.command.length?target:'等待任务'):'已停止')));return r}));
  $('recent').replaceChildren(...state.receipts.slice(0,4).map(r=>{const b=el('button','recent-row'),t=el('span');
    t.append(el('b','',titleOf(r.back,r.stake)),el('small','',shortDate(r.date)+' · 第 '+r.attempt+' 次尝试'));
    b.append(backSprite(r.back),t,el('span','score',fmt(r.score)));b.onclick=()=>chooseReplay(r.key);return b}));
  const old=$('replay-select').value;const available=state.receipts.filter(r=>r.replay);
  $('replay-select').replaceChildren(...available.map(r=>new Option(titleOf(r.back,r.stake)+'　'+shortDate(r.date)+'　'+fmt(r.score)+' 分',r.key)));
  if(available.some(r=>r.key===old))$('replay-select').value=old;
  if(!selectionFilled){
    $('exp-deck').replaceChildren(...state.decks.map(d=>new Option(d.name+'牌组',d.id)));
    $('exp-stake').replaceChildren(...stakes.map((s,i)=>new Option(s+'注',i+1)));
    $('transfer-back').replaceChildren(...state.decks.map(d=>new Option(d.name+'牌组',d.id)));
    $('transfer-stake').replaceChildren(...stakes.map((s,i)=>new Option(s+'注',i+1)));
    $('exp-deck').value='b_red';$('exp-stake').value='1';selectionFilled=true;
    try{const last=JSON.parse(localStorage.getItem('balatro:last-slot'));if(last&&deck(last.back)&&Number.isInteger(last.stake)&&last.stake>=1&&last.stake<=8&&/^[a-z0-9_\u3400-\u4dbf\u4e00-\u9fff-]{1,32}$/.test(last.slot)){selectJob(last);firstExperiment=false}}catch{}
  }
  $('manual').disabled=state.playing;
  $('manual').title=state.playing?'副本正在使用，可在后台队列选择局后暂停':'打开独立的 1 号存档副本';
  matrix();
}
async function refresh(){
  const s=await api('/api/state');const serial=JSON.stringify(s);state=s;
  if(serial!==lastSnapshot){lastSnapshot=serial;renderState()}
}
function selected(job){return job?.back===$('exp-deck').value&&job.stake===+$('exp-stake').value&&job.slot===$('exp-slot').value}
function selectJob(job){$('exp-deck').value=job.back;$('exp-stake').value=job.stake;$('exp-slot').value=job.slot}
function renderLive(s){
  const controlsChanged=liveStatus?.active!==s.active||liveStatus?.pausing!==s.pausing;
  liveStatus=s;const {active,job,pausing,pulse:p}=s,valid=job.mode==='validate'||p?.phase==='validate',pre=p?.phase==='pretrain',thisJob=selected(job);
  if(controlsChanged)updateForms();
  const rate=active&&p?.speed,phase=pausing?'暂停中':pre?'首盲出牌预训练':valid?'验证中':job.mode==='continuous'?'连续训练':'批次训练';
  put('exp-status',active?titleOf(job.back,job.stake)+' · '+job.slot+' · '+phase:exp?.error?'实验出错':'就绪');
  if(page==='experiment'&&$('live').textContent!==(active?phase:'待机'))$('live').replaceChildren(el('i'),document.createTextNode(active?phase:'待机'));
  put('speed-steps',rate?rate.steps_s.toFixed(1):'—');put('speed-games',rate?rate.games_min.toFixed(1):'—');put('speed-mean',rate?rate.steps_game.toFixed(1):'—');
  put('speed-window',!active?'未运行':pre?'仅统计完整实战局':rate?(valid?'验证中 · 上次训练窗口':'最近完整训练局')+' · '+rate.samples+' 局':valid?'仅统计训练，不计验证':'首局完成后显示速度');
  $('follow-job').hidden=!active||thisJob;
  const details=[];
  if(active){
    details.push(titleOf(job.back,job.stake)+' / '+job.slot);
    if(pre&&p.opening?.mastery)details.push('本地固定课程 · 批大小 '+(job.minibatch||1));
    else if(Number.isInteger(job.workers)&&job.workers>1)details.push(job.workers+' 进程并行 · 批大小 '+(job.minibatch||1));
    else if(Number.isInteger(job.minibatch)&&job.minibatch>1)details.push('单进程 · 批大小 '+job.minibatch+(Number.isInteger(job.threads)?' · '+job.threads+' 线程':''));
    else if(Number.isInteger(job.threads))details.push('CPU '+job.threads+' 线程');
    if(p){
      if(thisJob)put('train-total',fmt(p.games)+' 局 · '+fmt(p.wins)+' 胜');
      if(pre)details.push(p.opening?.mastery?'固定课程：已训练 '+fmt(p.opening.done)+' 例；每 '+p.opening.epoch_size+' 例逐型验收':'预训练 '+fmt(p.opening?.done)+'/'+fmt(p.opening?.total)+' 手');
      else if(valid)details.push('验证 '+p.valid_done+'/'+p.valid_total+' 局');
      else details.push('本次已完成 '+(p.games-job.start_games)+(job.mode==='batch'?'/'+job.count:'')+' 局');
      if(p.step)details.push('当前局第 '+p.step+' 步 · 底注 '+p.ante);
    }else details.push('等待任务上报');
    if(pausing)details.push(pre?'完成当前处理后保存已完成的预训练批次':'将在当前对局或批次结束后暂停')
  }else details.push('按本次任务最近 20 个完整训练局计算，验证和待机不计入。');
  put('speed-progress',details.join('　·　'))
}
function updateThreadsForm(){
  const ti=$('cpu-threads'),wi=$('cpu-workers'),mi=$('minibatch-size');
  const st=exp?.defaults?.threads,sw=exp?.defaults?.workers,sm=exp?.defaults?.minibatch;
  const hasThreads=Number.isInteger(st),hasParallel=Number.isInteger(sw)&&Number.isInteger(sm);
  if(!threadsDirty){
    if(hasThreads)ti.value=st;
    if(hasParallel){wi.value=sw;mi.value=sm}
  }
  ti.disabled=threadsBusy||!hasThreads;
  wi.disabled=threadsBusy||!hasParallel;
  mi.disabled=threadsBusy||!hasParallel;
  const valid=ti.validity.valid&&(!hasParallel||(wi.validity.valid&&mi.validity.valid));
  const changed=ti.valueAsNumber!==st||(hasParallel&&(wi.valueAsNumber!==sw||mi.valueAsNumber!==sm));
  $('save-threads').disabled=ti.disabled||!valid||!changed;
  put('cpu-threads-note',!exp?'正在读取性能设置…':!hasParallel?'当前后台版本尚未加载并行训练设置。请先暂停训练，关闭旧工作台，再运行 Launch.cmd。只刷新网页不会重启后台。':'全工作台共用，下次启动训练或验证生效；不改变模型结构或奖励配方。多进程并行时各工作进程自动单线程，验证同步复用进程池，每批平均梯度后更新一次权重。');
}
function expQuery(){return '?back='+encodeURIComponent($('exp-deck').value)+'&stake='+$('exp-stake').value+'&slot='+encodeURIComponent($('exp-slot').value)}
const modelKeys=['layers','heads','width'],modelSizes=new Map();
const modelPresets={light:{layers:1,heads:4,width:32},standard:legacyPretrainSpec};
let sizeVersion=0;
function currentExp(){return exp&&expKey===expQuery()}
function readSpec(){return Object.fromEntries(modelKeys.map(k=>[k,$('model-'+k).valueAsNumber]))}
function writeSpec(s){for(const k of modelKeys)$('model-'+k).value=s[k]}
function specKey(s){return modelKeys.map(k=>s[k]).join('/')}
function matchingPreset(s){return Object.keys(modelPresets).find(k=>specKey(modelPresets[k])===specKey(s))||'custom'}
function modelProblem(s=readSpec()){
  const invalid=modelKeys.find(k=>!Number.isInteger(s[k])||!$('model-'+k).validity.valid);
  return invalid?'请输入范围内的整数：'+({layers:'层数',heads:'头数',width:'宽度'}[invalid])+'。':s.width%s.heads?'宽度必须能被头数整除。':'';
}
function numericProblem(fields){
  for(const id of Object.values(fields)){
    const f=$(id);
    if(!Number.isFinite(f.valueAsNumber)||!f.validity.valid||(id==='rate'&&f.valueAsNumber<=0)){
      if(id==='rate')return '学习率须为有限正数。';
      return f.labels[0].textContent.trim()+'须为 '+f.min+'–'+f.max+(f.step==='1'?' 的整数':' 的数值')+'。';
    }
  }
  return '';
}
function groupProblem(group){
  if(group==='model')return modelProblem();
  if(group==='training')return numericProblem(trainingFields);
  if(group==='validation')return numericProblem(validationFields);
  return previewBill();
}
function updateForms(){
  const ready=!!currentExp(),status=liveStatus??exp,active=!!status?.active,blocked=!ready||expBusy||active;
  for(const id of ['exp-deck','exp-stake','exp-slot'])$(id).disabled=expBusy;
  for(const group of Object.keys(groupNames))$(group+'-fields').disabled=blocked||(group==='reward'&&!rewardSupported());
  const prior=exp?.action_head==='public-prior/1',clone=exp?.action_head==='behavior-clone/1';
  $('legacy-opening').hidden=prior||clone;$('mastery-note').hidden=!prior;$('clone-note').hidden=!clone;
  $('loss-discard-field').disabled=!lossPenaltySupported();
  const cp=ready?exp.checkpoint:null;
  const changed=cp&&specKey(readSpec())!==specKey(cp.model_spec),lockedMismatch=changed&&exp.model_locked;
  $('reset-opt').hidden=!lockedMismatch;
  if(!lockedMismatch)$('use-default-shape').checked=false;
  $('use-default-shape').disabled=blocked;
  let problem=false;
  for(const group of Object.keys(groupNames)){
    const error=ready?groupProblem(group):'';
    problem ||= !!error;
    $('apply-'+group).disabled=blocked||!!error;
    const hint=dirtyGroups.has(group)?'有未应用的草稿。':group==='model'?'只更新工作台的新模型默认。':group==='reward'&&!Array.isArray(cp?.config.ante_rewards)?'应用此组才会切换奖励规则。':'应用后更新当前实验及本组工作台默认。';
    put(group+'-note',!ready?'等待载入所选实验。':active?'有任务运行，请先局后暂停。':error||hint);
  }
  for(const id of ['train-batch','train-run','evaluate','reinitialize','import'])$(id).disabled=blocked;
  $('train-pause').disabled=!active||expBusy||!!status?.pausing;
  for(const group of ['training','validation'])$(group+'-saved').hidden=!ready||!dirtyGroups.has(group);
  for(const id of ['save-model','new-prior','fork'])$(id).disabled=blocked||problem;
  $('new-prior').hidden=!exp?.supports_public_prior;
  $('upgrade-split').hidden=!exp?.can_upgrade_split;$('upgrade-split').disabled=blocked;
  $('transfer').disabled=blocked||!exp?.has_network;
  $('transfer-version').options[1].disabled=!ready||!exp.best;
  if(!ready||!exp.best)$('transfer-version').value='latest';
  $('fork').textContent=changed&&(!exp.model_locked||$('use-default-shape').checked)?'新结构另存为实验（从零开始）':'另存独立分支';
  $('best').disabled=!ready||!exp.best;$('export').disabled=!ready;
  $('train-batch').textContent='训练 '+(ready?appliedCount(exp):'—')+' 局';
}
async function updateModelPreview(){
  const req=++sizeVersion;
  if(!currentExp()){put('model-size','等待读取');put('model-dims','');return}
  const s=readSpec(),reason=modelProblem(s),key=specKey(s),cp=exp.checkpoint;
  const kind='split-play-discard/1';
  put('model-dims',reason?'':'每头 '+(s.width/s.heads)+' 维 · 前馈宽度 '+(2*s.width)+' · 出牌/弃牌独立评分');
  if(reason){put('model-size','无效结构');return}
  const sizeKey=kind+'/'+key;
  let count=kind===exp.action_head&&key===specKey(cp.model_spec)?exp.parameters:modelSizes.get(sizeKey);
  if(count===undefined){
    put('model-size','计算参数量…');
    try{count=(await api('/api/model-size?'+new URLSearchParams({...s,head:kind}))).parameters;modelSizes.set(sizeKey,count)}
    catch(e){if(req===sizeVersion)put('model-size',e.message);return}
  }
  if(req===sizeVersion)put('model-size',fmt(count)+' 个可训练参数');
}
function rewardSupported(){return Array.isArray(exp?.defaults?.config?.ante_rewards)}
function lossPenaltySupported(){return rewardSupported()&&Number.isFinite(exp?.factory_config?.loss_discard_penalty)}
function shiftDecimal(value,places){
  const [m,e='0']=String(value).split('e');return Number(m+'e'+(Number(e)+places))
}
function readReward(){
  return {win_total:$('win_total').valueAsNumber,chip_share:shiftDecimal($('chip_share').valueAsNumber,-2),
          ante_rewards:rewardRows.map(row=>row.map(id=>$(id).valueAsNumber)),
          ...(lossPenaltySupported()?{loss_discard_penalty:$('loss_discard_penalty').valueAsNumber}:{})};
}
function readFields(fields){return Object.fromEntries(Object.entries(fields).map(([k,id])=>[k,$(id).valueAsNumber]))}
function readTraining(){
  return {...readFields(trainingFields),opening_assist:exp.action_head!=='behavior-clone/1'&&$('opening-assist').checked};
}
function groupValues(group){
  if(group==='model')return readSpec();
  if(group==='training')return readTraining();
  if(group==='validation')return readFields(validationFields);
  return readReward();
}
function budgetTotals(amounts,total){
  // Match the server's decimal comparison, including .1 + .2 = .3.
  const terms=[...amounts,total].map(n=>{
    const [m,e='0']=String(n).split('e');
    return [BigInt(m.replace('.','')),Number(e)-(m.split('.')[1]||'').length];
  });
  const scale=Math.min(...terms.map(t=>t[1]));
  const units=terms.map(([n,e])=>n*10n**BigInt(e-scale)),cap=units.pop();
  const allocated=units.reduce((a,b)=>a+b,0n),left=cap-allocated;
  return {allocated:Number(allocated+'e'+scale),left:Number(left+'e'+scale),over:left<0n};
}
function previewBill(){
  const {win_total,chip_share,ante_rewards,loss_discard_penalty:penalty=0}=readReward(),amounts=ante_rewards.flat();
  const limit=+$('win_total').max,percent=$('chip_share').valueAsNumber,penaltyLimit=+$('loss_discard_penalty').max;
  const num=x=>Number(x.toPrecision(8));
  const validAmount=x=>Number.isFinite(x)&&x>=0&&x<=limit;
  let problem=(!exp?'正在读取配方…':!rewardSupported()?'请重启工作台以启用按底注奖励。':
    !validAmount(win_total)?'整局通关总奖励须为 0–'+limit+'。':!Number.isFinite(percent)||percent<0||percent>100?'筹码引导比例须为 0–100%。':
    !amounts.every(validAmount)?'请填写全部预发额度（0–'+limit+'）。':
    !(penalty>=0&&penalty<=penaltyLimit)?'剩余弃牌每次扣分须为 0–'+penaltyLimit+'。':'');
  const totals=problem?null:budgetTotals(amounts,win_total);
  if(totals?.over)problem='预发额度之和不能超过整局通关总奖励。';
  $('reward-error').hidden=!problem;put('reward-error',problem);
  put('reward-budget',totals?'已分配 '+num(totals.allocated)+(totals.over?'　·　超出 '+num(-totals.left):'　·　至少留待通关 '+num(totals.left)):'');
  const i=+$('reward-example').value,quota=amounts[i],partial=.6*chip_share*quota;
  put('preview-bill',problem?'配方有效后显示结算预览。':'打到目标筹码的 60% 后出局：保留 '+num(partial)+
    (penalty>0?'，若还剩 2 次弃牌则另扣 '+num(2*penalty):'')+'；若通过，再补 '+num(quota-partial)+'，此盲合计 '+num(quota)+'；跳过：0。整局真正通关后，补到 '+num(win_total)+'。');
  return problem;
}
function setNumber(id,v){const input=$(id);if(input.valueAsNumber!==v)input.value=Number.isFinite(v)?v:''}
function writeReward(c){
  setNumber('win_total',c.win_total);setNumber('chip_share',shiftDecimal(c.chip_share,2));setNumber('loss_discard_penalty',c.loss_discard_penalty??0);
  rewardRows.forEach((row,i)=>row.forEach((id,j)=>setNumber(id,c.ante_rewards?.[i]?.[j])));
}
function appliedCount(s){return s.checkpoint.count??s.checkpoint.batch_count??s.count??s.defaults.count}
function syncGroups(s){
  const cp=s.checkpoint,c=cp.config,legacy=!Array.isArray(c.ante_rewards),count=appliedCount(s);
  if(!dirtyGroups.has('model')){
    writeSpec(s.defaults.model_spec);$('model-preset').value=matchingPreset(s.defaults.model_spec);
  }
  if(!dirtyGroups.has('training')){
    const training={...c,count};
    for(const [k,id] of Object.entries(trainingFields))setNumber(id,training[k]);
    $('opening-assist').checked=c.opening_assist===true;
  }
  if(!dirtyGroups.has('reward'))writeReward(legacy?s.defaults.config:c);
  if(!dirtyGroups.has('validation'))for(const [k,id] of Object.entries(validationFields))setNumber(id,c[k]);
  put('model-saved',(s.revision==null?'尚无已保存模型。':'当前存档结构 '+specKey(cp.model_spec)+' · '+fmt(s.parameters)+' 个可训练参数。')+' 工作台已应用的新模型默认：'+specKey(s.defaults.model_spec)+'。');
  put('training-saved','当前生效 · 学习率 '+c.rate+' · '+rlSummary(c)+' · 每批 '+count+' 局 · 首盲辅助 '+(c.opening_assist?'开':'关')+' / '+c.opening_samples+' 手');
  put('validation-saved','当前生效 · '+(c.every?'每 '+c.every+' 训练局验证':'仅手动验证')+' · '+c.size+' 个种子');
  $('reward-legacy').hidden=!legacy;
  put('reward-legacy',legacy?'当前仍按旧配方运行（小盲 '+c.small+'，大盲 '+c.big+'，Boss '+c.boss+'，进度 '+c.blind_progress+'，弃牌扣分 '+c.loss_discard_penalty+'）。下方以工作台默认配方填入待迁移值，仅在应用奖励组（或明确全量保存）后生效；保留权重与历史，从新阶段统计奖励。':'');
}
function rlSummary(c){
  return rlKeys.map((k,i)=>['折现','熵系数','安全上限','梯度采样'][i]+' '+(k==='sample_steps'&&c[k]===0?'全步':c[k]??'—')).join(' · ');
}
function buildRewardTable(){
  const options=[];
  rewardRows.forEach((row,i)=>{
    const tr=el('tr'),th=el('th','','底注 '+(i+1));th.scope='row';tr.append(th);
    row.forEach((id,j)=>{
      const name='底注 '+(i+1)+' '+rewardKinds[j],td=el('td'),label=el('label','',name),input=el('input');
      label.append(input);td.append(label);tr.append(td);
      Object.assign(input,{id,type:'number',min:'0',max:$('win_total').max,step:'any',required:true});
      options.push(new Option(name,i*rewardKinds.length+j));
    });
    $('ante-rewards').append(tr);
  });
  $('reward-example').replaceChildren(...options);$('reward-example').value='1';
}
function bumpDecimal(input,direction){
  const raw=input.value.toLowerCase();if(!raw||!Number.isFinite(input.valueAsNumber))return;
  const [mantissa,exponent]=raw.split('e'),places=(mantissa.split('.')[1]||'').length;
  const units=BigInt(mantissa.replace('.',''))+BigInt(direction);
  const digits=(units<0n?-units:units).toString().padStart(places+1,'0');
  let next=(units<0n?'-':'')+(places?digits.slice(0,-places)+'.'+digits.slice(-places):digits)+(exponent===undefined?'':'e'+exponent);
  const value=Number(next),min=input.min===''?-Infinity:+input.min,max=input.max===''?Infinity:+input.max;
  const clamped=Math.max(min,Math.min(max,value));
  if(!Number.isFinite(clamped)||(input.id==='rate'&&clamped<=0))return;
  if(clamped!==value){
    if(input.valueAsNumber===clamped)return;
    next=String(clamped);
  }
  input.value=next;input.dispatchEvent(new Event('input',{bubbles:true}))
}
function installDecimalControls(input){
  const label=input.parentElement,name=label.textContent.trim(),field=el('div','decimal-field'),row=el('div','decimal-control');
  if(label.closest('.reward-table'))label.classList.add('sr');
  label.before(field);field.append(label,row);label.htmlFor=input.id;row.append(input);
  const buttons=el('div','decimal-buttons');row.append(buttons);
  for(const [dir,icon,word] of [[1,'▴','增加'],[-1,'▾','减少']]){
    const b=el('button','',icon);b.type='button';b.setAttribute('aria-label',word+name);b.title=word+'末位数值';
    b.onclick=()=>bumpDecimal(input,dir);buttons.append(b)
  }
  input.addEventListener('keydown',e=>{if(e.key==='ArrowUp'||e.key==='ArrowDown'){e.preventDefault();bumpDecimal(input,e.key==='ArrowUp'?1:-1)}})
}
const TRAIN_BLOCK=100,TREND_WINDOW=5000;
function trainSeries(cp,start){
  const blocks=[];
  // A live older worker may still publish 50-game points.
  for(const r of cp.blocks||[]){
    const last=blocks.at(-1);
    if(last&&last.end-last.start===49&&r.end-r.start===49&&last.end+1===r.start&&(last.stage||0)===(r.stage||0)){
      blocks[blocks.length-1]={...last,end:r.end,reward:(last.reward+r.reward)/2,ante:(last.ante+r.ante)/2};
    }else blocks.push(r);
  }
  let pending=cp.pending?.n||0;
  const last=blocks.at(-1);
  if(cp.block_size!==TRAIN_BLOCK&&last&&last.end-last.start===49&&(last.stage||0)===(cp.stage||0)
    &&last.end+1===(cp.pending?.start??cp.games+1)&&pending<50)pending+=50;
  return {blocks:blocks.filter(r=>r.start>=start&&r.end<=cp.games&&r.end-r.start+1===TRAIN_BLOCK),pending}
}
function trendRange(rows,metric,fromZero=false){
  const values=rows.map(r=>r[metric]).filter(Number.isFinite);
  const floor=metric==='ante'&&!fromZero?1:0;
  if(!values.length)return [floor,floor+1];
  const min=Math.min(...values),max=Math.max(...values);
  const pad=(max-min)*.1 || (Math.abs(max)*.025 || .01);
  const ceiling=metric==='ante'?8:metric==='advance'?7:Infinity;
  if(metric==='reward')return fromZero?[min<0?min-pad:0,max>0?max+pad:(min===0?pad:0)]:[min-pad,max+pad];
  return [fromZero?0:Math.max(floor,min-pad),Math.min(ceiling,max+pad)];
}
function draw(){
  if(!exp)return;
  const cp=exp.checkpoint,k=$('metric').value,seq=r=>r.end??r.games;
  const start=Math.min(cp.games,Math.max(1,cp.games-TREND_WINDOW+1));
  const {blocks,pending}=trainSeries(cp,start),validation=(cp.validation||[]).filter(r=>(r.start??r.games)>=start&&r.games<=cp.games),recent=cp.history.slice(-80);
  const fromZero=$('trend-axis').value==='zero';
  const filtered=rows=>(k==='advance'?rows.filter(r=>Number.isFinite(r.ante)).map(r=>({...r,advance:r.ante-1})):rows).filter(r=>Number.isFinite(r[k]));
  const long=filtered(blocks),valid=filtered(validation);
  const range=trendRange([...long,...valid],k,fromZero);
  function chart(id,info,rows,start,end,[lo,hi],color,empty,extra=''){
    const last=rows.at(-1),num=x=>Number(x.toFixed(3));
    const summary=(last?'第 '+seq(last)+' 局 · '+(id==='recent-plot'?'本局值 ':'最新均值 ')+num(last[k]):empty)+extra;
    $(info).textContent=summary;
    const cv=$(id),w=cv.getBoundingClientRect().width;if(!w)return;
    const scale=devicePixelRatio||1;cv.width=w*scale;cv.height=130*scale;const c=cv.getContext('2d');c.scale(scale,scale);
    cv.onpointermove=null;cv.onpointerleave=null;
    if(!last)return;
    const x=r=>48+(w-63)*(seq(r)-start)/Math.max(1,end-start),y=r=>106-94*(r[k]-lo)/(hi-lo);
    cv.onpointermove=e=>{
      const px=e.clientX-cv.getBoundingClientRect().left;
      const r=rows.reduce((a,b)=>Math.abs(x(b)-px)<Math.abs(x(a)-px)?b:a);
      const where=id==='valid-plot'?'训练第 '+r.games+' 局时验证 '+r.n+' 局':r.end!=null?'训练第 '+r.start+'–'+r.end+' 局':'训练第 '+r.games+' 局';
      $(info).textContent=where+' · 到达底注 '+num(r.ante)+' · '+(id==='recent-plot'?'总奖励 ':'平均总奖励 ')+(Number.isFinite(r.reward)?num(r.reward):'未记录')
    };cv.onpointerleave=()=>{$(info).textContent=summary};
    const digits=Math.max(0,1-Math.floor(Math.log10((hi-lo)/2)));
    const tick=v=>digits>6?v.toExponential(2):String(Number(v.toFixed(digits)));
    c.font='11px system-ui';for(const v of [lo,(lo+hi)/2,hi]){let h=106-94*(v-lo)/(hi-lo);c.strokeStyle='#344339';c.beginPath();c.moveTo(48,h);c.lineTo(w-15,h);c.stroke();c.fillStyle='#aebdb3';c.fillText(tick(v),2,h+4,43)}
    c.fillText('第 '+start+' 局',48,126);if(end!==start){c.textAlign='right';c.fillText('第 '+end+' 局',w-8,126)}
    c.strokeStyle=c.fillStyle=color;c.beginPath();rows.forEach((r,i)=>i&&(r.stage||0)===(rows[i-1].stage||0)&&(id!=='plot'||rows[i-1].end+1===r.start)?c.lineTo(x(r),y(r)):c.moveTo(x(r),y(r)));c.stroke();for(const r of rows){c.beginPath();c.arc(x(r),y(r),2.5,0,2*Math.PI);c.fill()}
  }
  chart('plot','chart-info',long,start,cp.games,range,'#9de4b0','窗口内暂无完整百局均值',' · 本组 '+pending+'/'+TRAIN_BLOCK+' 局');
  chart('valid-plot','valid-info',valid,start,cp.games,range,'#e7c07a','尚无此指标的完整验证记录',cp.config.every?' · 每 '+cp.config.every+' 局验证':' · 仅手动验证');
  if($('recent-chart').open){const rows=filtered(recent);chart('recent-plot','recent-info',rows,rows[0]?.games??cp.games,cp.games,trendRange(rows,k,fromZero),'#9de4b0','尚无近期训练记录')}
}

async function refreshExp(force=false){
  const version=++requestVersion,key=expQuery(),seq=liveSeq,s=await api('/api/experiment'+key);
  if(version!==requestVersion||key!==expQuery())return;
  if(firstExperiment){firstExperiment=false;
    if(s.job?.back&&deck(s.job.back)&&!selected(s.job)){selectJob(s.job);return refreshExp(true)}
  }
  const cp=s.checkpoint;exp=s;updateThreadsForm();
  const opening=cp.opening_pretrain;
  put('opening-pretrain-status',!Number.isInteger(s.defaults?.config?.opening_samples)?'当前后台尚不支持修改预训练预算，请重启工作台。':cp.back==='b_plasma'?'等离子牌组不使用此老师。':!opening?'本实验尚未进行出牌预训练。':
    (opening.status==='running'?'已保存':opening.status==='limited'?'可用样本不足，已转入实战':'预训练已结束')+' · '+fmt(opening.samples)+'/'+fmt(opening.total)+' 手'+
    (opening.after?' · '+fmt(opening.after.n)+' 个未见种子的首手平均实得分（纯网络，仅出牌）：'+opening.before.mean.toFixed(1)+' → '+opening.after.mean.toFixed(1):''));
  const cert=cp.opening_mastery,prior=s.action_head==='public-prior/1';
  $('mastery-details').hidden=!(prior&&cert?.validated);
  if(prior){
    const status=!cert?'等待首次训练验收':cert.status==='done'?'固定课程已达标':cert.status==='limited'?'达到安全上限，未达标；实战训练未启动':'已暂停，可从完整批次续学';
    put('opening-pretrain-status',status+(cert?' · 已训练 '+cert.samples+' 例':''));
    $('mastery-rows').replaceChildren(...Object.entries(cert?.metrics||{}).map(([kind,orders])=>el('p','foot',kind+'：'+Object.entries(orders).map(([o,m])=>(o==='original'?'原序':'乱序')+' '+m.hits+'/'+m.n+'，估分对数误差 '+m.log_error.toFixed(3)).join('；'))));
  }
  if(s.action_head==='behavior-clone/1'){
    const bc=cp.behavior_clone;
    put('opening-pretrain-status',bc?'行为克隆已完成 '+fmt(bc.epochs)+' 轮 · '+fmt(bc.updates)+' 次更新':'此模型尚无完整轨迹行为克隆记录。');
  }
  if(expKey!==key){
    dirtyGroups.clear();$('use-default-shape').checked=false;
    ++inputVersion;showInput('',[]);try{localStorage.setItem('balatro:last-slot',JSON.stringify({back:cp.back,stake:cp.stake,slot:cp.slot}))}catch{}
  }
  expKey=key;
  syncGroups(s);
  const src=cp.origin;
  $('slot-label').textContent='当前存档：'+titleOf(cp.back,cp.stake)+' / '+cp.slot+(src?'　·　起始权重来自 '+titleOf(src.back,src.stake)+' / '+src.slot+'（第 '+fmt(src.games)+' 局）':'');
  $('save-path').textContent='当前存档：runs/interactive-lab/'+s.space+'/'+cp.back+'/stake-'+cp.stake+'/exp-'+cp.slot+'/latest.json · 每局覆盖保存'+(cp.stage_start!=null?' · 当前配置从第 '+(cp.stage_start+1)+' 局开始':'');
  $('slots').replaceChildren(...s.slots.map(k=>new Option(k,k)));
  if(s.error){workerNotice=s.error;msg(s.error)}
  else if(workerNotice){if($('notice').textContent===workerNotice)msg('');workerNotice=''};
  put('train-total',fmt(cp.games)+' 局 · '+fmt(cp.wins)+' 胜');
  if(seq===liveSeq||!liveStatus)renderLive(s);else renderLive(liveStatus);
  updateForms();updateModelPreview();
  const mark=[key,cp.stage||0,cp.games,cp.config.every,cp.validation.length,cp.valid_samples?.[0]?.id].join('|');
  if(!force&&mark===plotKey)return;
  plotKey=mark;
  const inStage=r=>(r.stage||0)===(cp.stage||0),measured=cp.history.slice(-100).filter(r=>inStage(r)&&typeof r.first_small==='boolean'),panel=cp.validation.filter(inStage).at(-1);
  $('opening-results').textContent='首个小盲通过：近期训练 '+(measured.length?measured.filter(r=>r.first_small).length+'/'+measured.length:'暂无新记录')+' · 最近无辅助验证 '+(Number.isInteger(panel?.first_small)?panel.first_small+'/'+panel.n:'暂无新记录')+'（跳过不算通过）';
  const bill=$('bill');bill.replaceChildren();
  if(cp.last&&(cp.history.at(-1)?.stage||0)===(cp.stage||0)){
    const z=cp.last,newBill=z.parts.length>=6;
    const values=[['种子',z.seed],...(z.counts?rewardKinds.map((name,i)=>[name+' × '+z.counts[i]+(newBill?' · 过盲补发':''),z.parts[i].toFixed(4)]):[['旧记录 · 过盲合计',z.parts[0].toFixed(4)]]),
      [newBill?'筹码引导 · 预发':z.progress==null?'旧记录 · 筹码奖励':'盲注进度（累计 '+fmt(+(100*z.progress).toFixed(1))+'%）',(z.parts.length>=5?z.parts[3]:z.parts.at(-1)).toFixed(4)],
      ...(newBill?[['整局通关 · 补差',z.parts[5].toFixed(4)]]:[]),
      ...(z.loss_discards!=null&&z.parts.length>=5?[['出局剩余弃牌 × '+z.loss_discards+' · 扣分',z.parts[4].toFixed(4)]]:[]),
      ['实得筹码（仅统计）',fmt(z.chips)],['当局总奖励',z.reward.toFixed(4)]];
    for(const [k,v] of values){let r=el('p');r.append(el('span','muted',k),el('strong','',v));bill.append(r)}
  }else bill.append(el('p','empty','按当前配置完成一局后显示奖励明细。'));
  draw();
  const vh=$('val-history');vh.replaceChildren();
  for(const row of cp.validation.slice(-5).reverse()){const r=el('div');r.append(el('span','','训练 '+row.games+' 局时'+(inStage(row)?'':' · 旧配置')),el('span','','平均底注 '+row.ante.toFixed(2)),el('b','',row.wins+'/'+row.n+' 胜'));vh.append(r)}
  if(!cp.validation.length)vh.append(el('p','empty','尚无验证记录。点击「立即验证」即可评测当前权重。'));
  await updateSamples(cp,key)
}
let sampleMenu='',traceKey='',traceReq=0,trace=null,inputVersion=0;
const zoneNames={board:'全局',round:'本轮',current:'当前盲注',blind:'盲注面板',handtype:'牌型等级与历史',hand:'手牌（从左到右）',jokers:'小丑（从左到右）',consumables:'消耗牌',shop:'商店',vouchers:'待购优惠券',packs:'待购卡包',pack:'已打开的卡包',opened:'剩余选牌',redeemed:'已兑换优惠券',tag:'持有标签',catalog:'牌库构成（无序计数）',usage:'消耗牌使用次数',last_score:'上手已结算得分',event:'近期执行动作',event_card:'动作所指物件'};
function showInput(label,rows){
  $('input-source').textContent=label;const box=$('input-rows');box.replaceChildren();const groups=new Map();
  for(const [z,v] of rows){if(!groups.has(z))groups.set(z,[]);groups.get(z).push(v)}
  for(const [z,items] of groups){const d=el('details');d.append(el('summary','',(zoneNames[z]||z)+' · '+items.length));for(const v of items)d.append(el('p','foot',Object.entries(v).map(([k,x])=>k+'='+x).join('　')));box.append(d)}
}
bind('preview-input',async()=>{const key=expQuery(),req=++inputVersion,v=await api('/api/player-input'+key);if(key===expQuery()&&req===inputVersion)showInput('开局示例 · '+v.rows.length+' 个对象 · '+v.actions+' 个公开候选（未启动训练）',v.rows)});
bind('trace-input',()=>{++inputVersion;showInput(trace?.last_input?.length?'所选轨迹 '+trace.seed+' · 第 '+trace.steps+' 步决策前':'请先在最近对局轨迹中选一局含输入快照的新记录。',trace?.last_input||[])});
async function updateSamples(cp,key){
  const training=$('trace-source').value==='train',rows=training?cp.history.slice(-8).reverse().filter(r=>r.id):cp.valid_samples||[];
  const menu=key+training+rows.map(r=>r.id).join(',');
  if(menu!==sampleMenu){
    const prev=$('sim-seed').value;sampleMenu=menu;
    $('sim-seed').replaceChildren(new Option(training?'跟随最近训练局':'跟随首个验证种子',''),...rows.map(r=>new Option('训练 #'+r.games+' · '+r.seed+' · 底注 '+r.ante+' · '+(r.win?'胜':'负'),r.id)));
    if(rows.some(r=>r.id===prev))$('sim-seed').value=prev;
  }
  const id=$('sim-seed').value||rows[0]?.id,mark=key+'|'+(id||training);
  if(traceKey===mark)return;
  if($('input-source').textContent.startsWith('所选轨迹'))showInput('',[]);
  traceKey=mark;const req=++traceReq;trace=null;stopSim();$('sim-replay').hidden=true;
  $('trace-info').textContent=id?'读取对局…':training?'完成一局新训练后显示。':'完成一次手动或定期验证后显示。';
  if(!id)return;
  let r;try{r=await api('/api/trace'+key+'&id='+encodeURIComponent(id))}catch(e){if(req===traceReq)traceKey='';throw e}
  if(req!==traceReq||key!==expQuery())return;
  if(!r){$('trace-info').textContent='这局已被更新的轨迹替代。';return}
  trace=r;$('trace-info').textContent=r.seed+' · '+(r.win?'通关':'落败')+' · 过盲 '+r.clears+' · 筹码 '+fmt(r.chips)+' · 总奖 '+Number(r.reward.toFixed(4))+' · 已保留 '+r.tape.length+'/'+r.steps+' 步';
  $('sim-replay').hidden=!r.tape.length;$('sim-seek').max=Math.max(0,r.tape.length-1);$('sim-seek').value=0;simFrame()
}
const selection=()=>({back:$('exp-deck').value,stake:+$('exp-stake').value,slot:$('exp-slot').value});
async function postExperiment(payload,onSaved){
  expBusy=true;updateForms();
  try{
    const v=await api('/api/experiment',payload);
    onSaved?.();msg(v.message);
  }finally{
    try{await refreshExp(true)}catch(e){msg(e.message)}
    expBusy=false;updateForms();
  }
}
async function startExperiment(action){
  if(action==='pause')return postExperiment({action,...selection()});
  if(!currentExp())throw Error('请等待所选实验加载完成');
  return postExperiment({action,use_saved:true,...selection(),revision:exp.revision,defaults_revision:exp.defaults.revision});
}
async function applyGroup(group){
  if(!currentExp())throw Error('请等待所选实验加载完成');
  const problem=groupProblem(group);if(problem)throw Error(problem);
  await postExperiment({action:'apply_group',group,...selection(),revision:exp.revision,
    defaults_revision:exp.defaults.revision,values:groupValues(group)},()=>{
    dirtyGroups.delete(group);if(group==='model')$('use-default-shape').checked=false;
  });
}
async function legacyExperiment(action,extra={}){
  if(!currentExp())throw Error('请等待所选实验加载完成');
  for(const group of Object.keys(groupNames)){const problem=groupProblem(group);if(problem)throw Error(groupNames[group]+'：'+problem)}
  const cp=exp.checkpoint,preferred=readSpec(),spec=exp.model_locked&&!$('use-default-shape').checked?cp.model_spec:preferred;
  if(action==='config'){
    if(exp.model_locked&&specKey(spec)!==specKey(cp.model_spec)){
      if(!confirm('重置当前实验 '+titleOf(cp.back,cp.stake)+' / '+cp.slot+'？\n结构从 '+specKey(cp.model_spec)+' 改为 '+specKey(spec)+'，无法沿用权重。原模型、验证最佳和曲线将被覆盖，'+fmt(cp.games)+' 局计数归零。此操作还会全量保存四组表单。'))return;
      extra={...extra,confirm_reset:{...selection(),games:cp.games,stage:cp.stage||0,old:cp.model_spec,new:spec}};
    }else if(!confirm('全量保存（旧流程）？这会同时提交四组表单（包括未应用的草稿），并更新工作台默认。'))return;
  }
  const {count,...training}=readTraining();
  await postExperiment({action,...selection(),count,config:{...training,...readReward(),...readFields(validationFields)},
    model_spec:spec,default_model_spec:preferred,defaults_revision:exp.defaults.revision,...extra},()=>{
    if(action==='config'){dirtyGroups.clear();$('use-default-shape').checked=false}
    else $('exp-slot').value=extra.dest;
  });
}
const words={select:'进入盲注',skip:'跳过盲注',reroll_boss:'重掷首领',play:'出牌',discard:'弃牌',use:'使用消耗牌',sell_joker:'出售小丑',sell_consumable:'出售消耗牌',buy:'购买',buy_use:'买入并使用',redeem:'兑换优惠券',open:'开卡包',reroll:'刷新商店',end_shop:'离开商店',cash_out:'结算',pick:'选择卡牌',skip_pack:'跳过卡包',move_joker:'调整小丑顺序',sort:'整理手牌',move_hand:'调整手牌顺序'};
function actionName(a){
  const [k,...args]=String(a||'').split(' ');if(k==='play'||k==='discard'){const bits=Number(args[0]).toString(2).replaceAll('0','').length;return (words[k]||k)+' · '+bits+' 张'}
  return (words[k]||k)+(args.length&&['buy','open','sell_joker','sell_consumable','pick','use','redeem','buy_use'].includes(k)?' · 第 '+(Number(args[0])+1)+' 项':'');
}
const stateNames={BLIND_SELECT:'选择盲注',SELECTING_HAND:'选择手牌',ROUND_EVAL:'回合结算',SHOP:'商店',GAME_OVER:'对局结束',BUFFOON_PACK:'小丑包',PLANET_PACK:'星球包',TAROT_PACK:'塔罗包',SPECTRAL_PACK:'幻灵包',STANDARD_PACK:'标准包'};
function stopNative(){clearInterval(playTimer);playTimer=0;$('play').textContent='▶ 慢放'}
function stopSim(){clearInterval(simTimer);simTimer=0;$('sim-play').textContent='▶ 慢放'}
function simFrame(){
  const z=trace?.tape[+$('sim-seek').value];if(!z)return;
  const labels={next_round:'离开商店',pack:'开包选择',sell:'出售'};
  const detail=(z.cards.length?z.cards.join(' '):Object.entries(z.args).filter(([k])=>k!=='category_probs'&&k!=='within_prob').map(([k,v])=>k+'='+v).join(' '))+
    (z.args.hand_hint?' · '+z.args.hand_hint.kind+' Lv.'+z.args.hand_hint.level+' 基础 '+z.args.hand_hint.chips+'×'+z.args.hand_hint.mult:'')+
    (Number.isFinite(z.args.forecast_next_best)?'（估换后机会 '+fmt(z.args.forecast_next_best)+(Number.isFinite(z.args.next_plain_best)?' / 实际补牌可打 '+fmt(z.args.next_plain_best):'')+'）':'')+
    (Number.isFinite(z.args.forecast_chips)?'（估 '+fmt(z.args.forecast_chips)+' / 实得 '+fmt(z.args.actual_chips)+'）':'')+
    (z.args.order_swaps?'（附属换位 '+z.args.order_swaps+' 次）':'')+(z.args.order_fallback?'（已回到原序）':'');
  $('sim-frame').textContent='底注 '+z.ante+' · '+({SMALL:'小盲',BIG:'大盲',BOSS:'Boss'}[z.blind]||stateNames[z.state]||z.state)+'　'+(labels[z.method]||words[z.method]||z.method)+' '+detail+'　｜　本手 +'+fmt(z.gain)+' 筹码 · 本步奖励 '+Number(z.reward.toFixed(5))+' · 资金 $'+fmt(z.money);
  const why=[];
  if(z.args.category_probs){const names={play:'出牌',discard:'弃牌',use:'用道具',other:'其他'};why.push('策略类别概率：'+Object.entries(z.args.category_probs).map(([k,v])=>names[k]+' '+(100*v).toFixed(1)+'%').join('、')+'；所选方案类内概率 '+(100*z.args.within_prob).toFixed(1)+'%')}
  if(Array.isArray(z.args.hand_order))why.push('执行时从左到右的原手牌槽位：'+z.args.hand_order.map(i=>i+1).join('、'));
  $('sim-frame').title=why.join('；');
  $('sim-step').textContent=z.step+' / '+trace.steps
}
function frame(){
  const n=+$('seek').value,z=frames[n];$('r-step').textContent=frames.length?(n+1)+' / '+frames.length:'—';
  for(const id of ['play','next','prev','seek'])$(id).disabled=!z;
  if(!z){$('frame-action').textContent='暂无动作';$('frame-state').textContent='';$('frame-chips').textContent='—';$('frame-facts').replaceChildren();$('moves').replaceChildren();return}
  $('frame-action').textContent=actionName(z.action);$('frame-state').textContent=(stateNames[z.state]||z.state||'')+(z.terminal==='won'?' · 通关':'');
  $('frame-chips').textContent=fmt(z.chips);$('frame-facts').replaceChildren(...[['底注',z.ante],['回合',z.round],['资金','$'+fmt(z.money)],['剩余出牌',z.hands],['剩余弃牌',z.discards]].map(([k,v])=>el('span','',k+'　'+(v??'—'))));
  const list=$('moves');list.replaceChildren();for(let i=Math.max(0,n-3);i<=Math.min(n+3,frames.length-1);i++){
    const b=el('button','move-row'+(i===n?' selected':''));b.append(el('span','','#'+(i+1)),el('b','',actionName(frames[i].action)),el('small','','底注 '+frames[i].ante));
    b.onclick=()=>{stopNative();$('seek').value=i;frame()};list.append(b);
  }
}
async function loadReplay(){
  stopNative();const key=$('replay-select').value,v=++replayVersion;frames=[];frame();if(!key)return;
  const data=await api('/api/replay?key='+encodeURIComponent(key));if(v!==replayVersion)return;
  frames=data;const row=state.receipts.find(r=>r.key===key);
  $('replay-context').textContent=titleOf(row.back,row.stake)+'　/　第 '+row.attempt+' 次尝试';
  $('seek').max=Math.max(0,frames.length-1);$('seek').value=0;frame();
}
function chooseReplay(key){$('replay-select').value=key;go('replay');loadReplay().catch(e=>msg(e.message));window.scrollTo(0,0)}
function shift(id,delta,fn){const s=$(id);s.value=Math.max(0,Math.min(+s.max,+s.value+delta));fn()}
async function campaign(action){msg((await api('/api/campaign',{action})).message);await refresh()}
document.querySelectorAll('.nav').forEach(b=>b.onclick=()=>{go(b.dataset.page);window.scrollTo(0,0)});
window.addEventListener('hashchange',()=>go(location.hash.slice(1)));
$('deck-filter').onchange=matrix;bind('close',()=>$('detail').close());
bind('detail-exp',()=>{const d=deck(detailDeck);$('detail').close();if(!expBusy){$('exp-deck').value=d.id;$('exp-stake').value=Math.min(8,d.wins.reduce((n,x,i)=>x?i+1:n,0)+1);updateForms()}go('experiment')});
bind('see-runs',()=>go('replay'));bind('manual',()=>campaign('manual'));bind('resume-campaign',()=>campaign('resume'));bind('pause-campaign',()=>campaign('pause'));
for(const id of ['exp-deck','exp-stake','exp-slot'])$(id).onchange=()=>{updateForms();updateModelPreview();refreshExp(true).catch(e=>msg(e.message))};
$('exp-slot').oninput=updateForms;
buildRewardTable();
document.querySelectorAll('#reward-fields input[step="any"], #rate').forEach(installDecimalControls);
function editGroup(group){dirtyGroups.add(group);updateForms();if(group==='model')updateModelPreview()}
for(const k of modelKeys)$('model-'+k).oninput=()=>{$('model-preset').value='custom';$('use-default-shape').checked=false;editGroup('model')};
$('model-preset').onchange=()=>{
  const spec=modelPresets[$('model-preset').value];
  if(spec){writeSpec(spec);$('use-default-shape').checked=false}
  editGroup('model');
};
$('use-default-shape').onchange=updateForms;
for(const group of Object.keys(groupNames))bind('apply-'+group,()=>applyGroup(group));
for(const id of ['cpu-threads','cpu-workers','minibatch-size'])$(id).oninput=()=>{threadsDirty=true;updateThreadsForm()};
bind('save-threads',async()=>{
  if($('save-threads').disabled)return;
  const threads=$('cpu-threads').valueAsNumber;
  const payload={action:'threads',threads};
  const hasParallel=Number.isInteger(exp?.defaults?.workers)&&Number.isInteger(exp?.defaults?.minibatch);
  if(hasParallel){payload.workers=$('cpu-workers').valueAsNumber;payload.minibatch=$('minibatch-size').valueAsNumber}
  threadsBusy=true;updateThreadsForm();
  try{
    const v=await api('/api/experiment',payload);
    if(exp){
      exp.defaults.threads=threads;
      if(hasParallel){exp.defaults.workers=payload.workers;exp.defaults.minibatch=payload.minibatch}
    }
    threadsDirty=false;msg(v.message);
  }finally{threadsBusy=false;updateThreadsForm()}
});
bind('save-model',()=>legacyExperiment('config'));
bind('new-prior',async()=>{
  const dest=prompt('新先验实验名（使用完整表单，从零开始；不覆盖原实验或启动训练）')?.trim();
  if(dest)await legacyExperiment('new_prior',{dest,model_spec:readSpec()});
});
bind('upgrade-split',async()=>{
  const ident=selection();
  if(!confirm('升级「'+ident.slot+'」？保留编码器、出牌和其他动作权重、累计局数及预训练游标；弃牌、类别选择和动作内顺序从中性开始。原检查点会备份，验证开启新阶段。'))return;
  await postExperiment({action:'upgrade_split',...ident,confirm_upgrade:{...ident,revision:exp.revision}});
});
bind('reinitialize',async()=>{
  const cp=exp.checkpoint,ident=selection(),revision=exp.revision;
  if(!confirm('重新随机初始化「'+titleOf(cp.back,cp.stake)+' / '+cp.slot+'」？\n将覆盖当前模型，清除 '+fmt(cp.games)+' 局的进度、最佳检查点和轨迹。保留层数、头数、宽度和配方；动作头使用当前版本。不应用未保存的编辑。若需保留权重，请先导出。'))return;
  await postExperiment({action:'reinitialize',...ident,confirm_reinit:{...ident,revision}},()=>{$('use-default-shape').checked=false});
});
$('training-fields').oninput=()=>editGroup('training');
$('validation-fields').oninput=()=>editGroup('validation');
$('reward-fields').oninput=()=>editGroup('reward');
$('reward-example').onchange=previewBill;
bind('default-cfg',()=>{if(exp?.factory_config){writeReward(exp.factory_config);editGroup('reward')}});
bind('train-batch',()=>startExperiment('batch'));bind('train-run',()=>startExperiment('continuous'));bind('train-pause',()=>startExperiment('pause'));bind('evaluate',()=>startExperiment('validate'));
bind('export',()=>{const a=el('a');a.href='/api/export'+expQuery();a.download='';a.click()});bind('import',()=>$('file').click());
$('file').onchange=async e=>{try{
  const f=e.target.files[0],key=expQuery();if(!f)return;
  if(f.size>(exp?.max_import_bytes??8*1024*1024))throw Error('检查点大于 8 MiB');
  const checkpoint=JSON.parse(await f.text());
  if(key!==expQuery()||$('import').disabled)throw Error('实验选择或运行状态已变化，请重新选择检查点');
  await postExperiment({action:'import',...selection(),checkpoint},()=>{dirtyGroups.clear();$('use-default-shape').checked=false});
}catch(err){msg(err.message)}finally{e.target.value=''}};
$('replay-select').onchange=()=>loadReplay().catch(e=>msg(e.message));$('seek').oninput=()=>{stopNative();frame()};
bind('follow-job',async()=>{if(!expBusy&&liveStatus?.active){selectJob(liveStatus.job);updateForms();await refreshExp(true)}});
bind('prev',()=>{stopNative();shift('seek',-1,frame)});bind('next',()=>{stopNative();shift('seek',1,frame)});
bind('play',()=>{if(playTimer)return stopNative();if(+$('seek').value===+$('seek').max)$('seek').value=0;frame();$('play').textContent='Ⅱ 暂停';playTimer=setInterval(()=>{if(+$('seek').value>=+$('seek').max)return stopNative();shift('seek',1,frame)},550)});
for(const id of ['trace-source','sim-seed'])$(id).onchange=()=>{if(exp)updateSamples(exp.checkpoint,expQuery()).catch(e=>msg(e.message))};
for(const id of ['metric','trend-axis']){
  try{const v=localStorage.getItem('balatro:trend:'+id);if([...$(id).options].some(o=>o.value===v))$(id).value=v}catch{}
  $(id).onchange=()=>{try{localStorage.setItem('balatro:trend:'+id,$(id).value)}catch{}draw()}
}
$('recent-chart').ontoggle=draw;
$('sim-seek').oninput=()=>{stopSim();simFrame()};
bind('sim-play',()=>{if(simTimer)return stopSim();if(+$('sim-seek').value>=+$('sim-seek').max)$('sim-seek').value=0;simFrame();$('sim-play').textContent='Ⅱ 暂停';simTimer=setInterval(()=>{if(+$('sim-seek').value>=+$('sim-seek').max)return stopSim();shift('sim-seek',1,simFrame)},550)});
window.addEventListener('resize',()=>{if(page==='experiment'&&exp)draw()});
// Progress uses a tiny heartbeat. Fetch histories/traces less frequently, and
// never pile up overlapping requests when a tab is hidden or the machine is busy.
let polling=false,livePolling=false,pollTimer=0,liveTimer=0,overviewAt=0;
function wakeLive(){clearTimeout(liveTimer);if(!livePolling&&!document.hidden&&page==='experiment')tickLive()}
async function tickLive(){
  if(livePolling||document.hidden||page!=='experiment')return;livePolling=true;
  let delay=1500;
  try{
    const s=await api('/api/live');
    if(!document.hidden&&page==='experiment'){++liveSeq;renderLive(s);delay=s.active?250:1500}
  }catch(e){if(page==='experiment'){$('speed-window').textContent='实时连接中断，正在重试';for(const id of ['speed-steps','speed-games','speed-mean'])put(id,'—')}}finally{
    livePolling=false;if(!document.hidden&&page==='experiment')liveTimer=setTimeout(tickLive,delay)
  }
}
async function poll(){
  if(polling||document.hidden||isPretrain(page))return;polling=true;
  try{
    if(!state||performance.now()>=overviewAt){await refresh();overviewAt=performance.now()+5000}
    if(page==='experiment')await refreshExp();
    if(page==='replay'&&!frames.length&&state.receipts.length)await loadReplay()
  }catch(e){if(!isPretrain(page))msg(e.message)}finally{
    polling=false;if(!document.hidden&&!isPretrain(page))pollTimer=setTimeout(poll,page==='experiment'&&liveStatus?.active?1600:3500)
  }
}
document.addEventListener('visibilitychange',()=>{
  clearTimeout(pollTimer);clearTimeout(liveTimer);clearTimeout(pretrainTimer);
  if(!document.hidden){poll();wakeLive();wakePretrain()}
});

const pretrainSlotOK=slot=>/^[a-z0-9_\u3400-\u4dbf\u4e00-\u9fff-]{1,32}$/.test(slot);
const pretrainSlotHint='存档名限 1–32 个汉字、小写英文字母、数字、短横线或下划线';
const pretrainStatus={idle:'就绪',queued:'等待启动',starting:'启动中',running:'运行中',paused:'已暂停',done:'已完成',failed:'任务出错',error:'任务出错',interrupted:'已中断'};
const pretrainPhase={scan:'读取对局',train:'训练',validate:'验证',validation:'验证',done:'完成'};
const pretrainViews={};
let pretrainTimer=0,pretrainFetching=false,pretrainRev=0,pretrainAgain=false;
const pretrainQuery=(kind,slot)=>'?'+new URLSearchParams({kind,slot});
const pretrainNumber=n=>Number.isFinite(n)?n.toLocaleString('zh-CN',{maximumSignificantDigits:5}):'—';
const pretrainPercent=n=>Number.isFinite(n)?(100*n).toFixed(1)+'%':'—';
function pretrainChoices(select,items,preferred,placeholder){
  const selected=select.value;
  const pending=selected&&!items.some(x=>x.id===selected);
  const options=pending?[...items,{id:selected,name:'已不可用：'+selected}]:items;
  const key=JSON.stringify(options);
  if(select.dataset.choices===key)return;
  select.dataset.choices=key;
  select.replaceChildren(...(options.length?options.map(({id,name})=>new Option(name,id)):[new Option(placeholder,'')]));
  if(selected)select.value=selected;
  else if(preferred&&items.some(x=>x.id===preferred))select.value=preferred;
}
function renderPretrainInheritance(kind,data){
  const saved=data?.settings,preview=data?.inherited,box=$(kind+'-inherited'),body=$(kind+'-inherited-values');
  box.hidden=!saved&&!preview;
  if(box.hidden)return;
  const snapshot=saved||preview,legacyShape=!!saved&&!saved.model_spec,legacyRecipe=kind==='fixed'&&!!saved&&!saved.config;
  const spec=snapshot.model_spec||(legacyShape?legacyPretrainSpec:null),cfg=snapshot.config||(legacyRecipe?factoryReward:null);
  const key=JSON.stringify([!!saved,legacyShape,legacyRecipe,spec,cfg]);
  if(body.dataset.snapshot===key)return;
  body.dataset.snapshot=key;
  put(kind+'-inherited-title',saved?'任务快照 · 续跑沿用':'新任务将继承 · 启动时读取');
  body.replaceChildren(el('p','foot','模型结构（层数 / 头数 / 宽度）：'+(spec?specKey(spec):'—')+(legacyShape?'（旧版固定结构）':'')));
  if(kind==='bc'){
    body.append(el('p','foot','RL 配置：不继承（监督学习）。'));return;
  }
  if(!cfg)return;
  if(legacyRecipe)body.append(el('p','foot','旧任务未保存 RL 配置快照，使用出厂奖励及旧版训练选项。'));
  else{
    body.append(el('p','foot','训练更新 · '+rlSummary(cfg)+' · 首盲辅助 '+(cfg.opening_assist?'开':'关')),
      el('p','foot','配方中的正式训练字段 · 首盲预算 '+(cfg.opening_samples??'—')+' 手 · '+(cfg.every?'每 '+cfg.every+' 局验证':'仅手动验证')+' · '+(cfg.size??'—')+' 个种子（此任务不用这组排程）'));
  }
  if(!Array.isArray(cfg.ante_rewards))return;
  const reward=el('details');
  reward.append(el('summary','','奖励配方'+(legacyRecipe?'（出厂）':'')+' · 通关总奖 '+cfg.win_total+' · 筹码引导 '+shiftDecimal(cfg.chip_share,2)+'% · 剩余弃牌每次扣 '+(cfg.loss_discard_penalty??0)),
    ...cfg.ante_rewards.map((row,i)=>el('p','foot','底注 '+(i+1)+' · '+row.map((v,j)=>rewardKinds[j]+' '+v).join(' / '))));
  body.append(reward);
}
function bcValidationCells(result){
  return [fmt(result.games),fmt(result.wins)+' / '+fmt(result.n),pretrainPercent(result.n>0?result.wins/result.n:NaN),
    pretrainNumber(result.mean_ante),pretrainNumber(result.mean_reward)];
}
function renderBCValidation(view,p,v2){
  $('bc-validation').hidden=!v2;
  if(!v2)return;
  const best=p?.best;
  if(best){
    const [games,score,rate,ante,reward]=bcValidationCells(best);
    put('bc-best','最佳基座 · 累计训练 '+games+' 局 · 胜率 '+rate+'（'+score+'） · 平均底注 '+ante+' · 平均奖励 '+reward);
  }else put('bc-best','尚无最佳基座的验证成绩');
  const rows=p?.validations||[],key=JSON.stringify(rows);
  if(view.validationKey===key)return;
  view.validationKey=key;
  const body=$('bc-validations');
  body.replaceChildren(...rows.slice().reverse().map(result=>{
    const tr=el('tr');tr.append(...bcValidationCells(result).map(value=>el('td','',value)));return tr;
  }));
  if(!rows.length){const row=body.insertRow(),cell=row.insertCell();cell.colSpan=5;cell.textContent='暂无固定实战验证记录';}
}
function renderPretrain(kind){
  const view=pretrainViews[kind],get=id=>$(kind+'-'+id),slot=get('slot').value,data=view.data;
  const p=data?.progress,active=data?.active,own=active?.kind===kind&&active?.slot===slot;
  const saved=data?.settings,exists=!!saved||data?.slots?.includes(slot)||own;
  const bc=kind==='bc',v2=bc&&saved?.schedule==='games-v2',legacy=bc&&!!saved&&!v2;
  const dep=data?.[bc?'sources':'decks']||[],select=get('settings').querySelector('select');
  if(data){
    const names=data.slots||[],list=get('slots'),key=JSON.stringify(names);
    if(list.dataset.names!==key){list.dataset.names=key;list.replaceChildren(...names.map(s=>new Option(s,s)))}
    pretrainChoices(select,dep,kind==='fixed'?'b_red':null,kind==='fixed'?'暂无牌组':'暂无数据源');
  }
  if(bc){
    put('bc-speed',Number.isFinite(p?.steps_s)?p.steps_s.toFixed(1):'—');
    get('source-help').hidden=!data||dep.length>0;
    get('legacy-note').hidden=!legacy;
    get('best-rule').hidden=legacy;
    get('legacy-loss').hidden=get('legacy-accuracy').hidden=!legacy;
    put('bc-pause',legacy?'轮末暂停':'局后暂停');
  }
  get('settings').hidden=!!saved;
  get('settings').disabled=!data||!!exists||(bc&&view.busy);
  get('saved').hidden=!saved;
  if(saved){
    const fields=[...get('settings').querySelectorAll('[name]')];
    const values=fields.filter(f=>!legacy||Object.hasOwn(saved,f.name)).map(f=>{
      const value=saved[f.name];
      const label=legacy&&f.name==='episodes'?'总对局数（含留出）':f.labels[0].firstChild.textContent.trim();
      const display=f===select?dep.find(x=>x.id===value)?.name:f.name==='stake'?f.options[value-1]?.text:null;
      const off=v2&&value===0?(f.name==='verify_every'?'（仅手动）':f.name==='save_every'?'（关闭定期保存）':''):'';
      return label+'：'+(display??value??'—')+off;
    });
    put(kind+'-saved','已保存的配置（续跑时不变） · '+values.join('　·　'));
  }
  renderPretrainInheritance(kind,data);
  const locked=!!view.busy||!!view.requestError||!data;
  get('start').disabled=locked||!!active||!!exists||!dep.some(x=>x.id===select.value);
  get('resume').disabled=locked||!!active||!data?.can_resume;
  get('pause').disabled=locked||!own||!!data?.pausing;
  get('base').disabled=locked||!data?.has_best;
  if(bc){
    const manualLocked=locked||!own||!v2||!!data.pausing||!!data.saving||!!data.verifying||
      !!data.error||p?.status==='done';
    get('save').disabled=get('verify').disabled=manualLocked;
    get('latest').disabled=locked||!data?.has_latest;
  }
  const err=view.requestError||data?.error||'';
  put(kind+'-error',err);get('error').hidden=!err;
  const status=view.busy?'正在提交':view.requestError?'读取失败':!pretrainSlotOK(slot)?'存档名无效':!data?'正在读取':own&&data.pausing?'等待暂停':err?'任务出错':own&&(!p?.status||p.status==='paused')?'运行中':pretrainStatus[p?.status]||p?.status||(exists?'已有存档':'就绪');
  put(kind+'-status',status);
  if(page===kind){
    const label=view.requestError?'预训练连接中断':data?'预训练服务已连接':'连接预训练服务';
    if($('live').textContent!==label)$('live').replaceChildren(el('i'),document.createTextNode(label));
  }
  const details=[];
  if(active&&!own)details.push('预训练任务占用中：'+(pageNames[active.kind]||active.kind)+' / '+active.slot);
  if(own&&data.pausing)details.push(legacy?'将在本轮结束后保存并暂停':'将在本局结束后保存并暂停');
  if(v2){
    if(own&&data.saving)details.push('latest 保存请求处理中');
    if(own&&data.verifying)details.push('固定实战验证请求处理中');
    if(p?.performance)details.push('当前批大小 '+fmt(p.performance.batch_size)+' · 并行 '+fmt(p.performance.lanes)+' 路');
    details.push('累计训练 '+fmt(p?.games)+' / '+fmt(p?.total_games)+' 局');
    details.push(p?.latest_games==null?'尚无 latest 保存进度':'latest 已保存至 '+fmt(p.latest_games)+' 局');
  }
  if(p?.phase)details.push('阶段：'+(pretrainPhase[p.phase]||p.phase));
  if(p?.round!=null||p?.rounds!=null)details.push((kind==='fixed'?'已完成轮次 ':'轮次 ')+fmt(p.round)+' / '+fmt(p.rounds));
  if(kind==='fixed'){
    if(p?.games!=null||p?.total_games!=null)details.push('训练 '+fmt(p.games)+' / '+fmt(p.total_games)+' 局');
    if(p?.validated!=null&&p?.valid_size!=null&&['validate','validation'].includes(p.phase))details.push('本轮验证 '+fmt(p.validated)+' / '+fmt(p.valid_size)+' 局');
    put('fixed-best',p?.best?.valid_reward!=null?'最佳验证：第 '+fmt(p.best.round)+' 轮 · '+pretrainNumber(p.best.valid_reward):'');
  }else if(bc&&p){
    if(p.decisions!=null)details.push('决策数 '+fmt(p.decisions));
    if(p.loss!=null)details.push('损失 '+pretrainNumber(p.loss));
    if(p.accuracy!=null)details.push('准确率 '+pretrainPercent(p.accuracy));
  }
  put(kind+'-progress',details.join('　·　')||(!pretrainSlotOK(slot)?pretrainSlotHint:!data?'等待状态…':exists?'尚未上报进度':'此名称暂无存档，可新建任务。'));
  if(bc)renderBCValidation(view,p,v2);
  const rows=p?.history||[],historyKey=JSON.stringify([legacy,rows]);
  if(view.historyKey!==historyKey){
    view.historyKey=historyKey;
    const body=get('history');
    body.replaceChildren(...rows.slice().reverse().map(row=>{
      const tr=el('tr');
      const cells=kind==='fixed'?[pretrainNumber(row.train_reward),pretrainNumber(row.valid_reward)]:[
        pretrainNumber(row.train?.loss),pretrainPercent(row.train?.accuracy)];
      if(legacy)cells.push(pretrainNumber(row.validation?.loss),pretrainPercent(row.validation?.accuracy));
      tr.append(...[fmt(row.round),...cells].map(value=>el('td','',value)));return tr;
    }));
    if(!rows.length){const row=body.insertRow(),cell=row.insertCell();cell.colSpan=legacy?5:3;cell.textContent='暂无完整轮次';}
  }
}
function wakePretrain(delay=0){
  clearTimeout(pretrainTimer);
  if(!isPretrain(page)||document.hidden)return;
  if(pretrainFetching){pretrainAgain=true;return}
  pretrainTimer=setTimeout(tickPretrain,delay);
}
async function tickPretrain(){
  if(pretrainFetching||!isPretrain(page)||document.hidden)return;
  const kind=page,view=pretrainViews[kind],slot=$(kind+'-slot').value,rev=pretrainRev;
  renderPretrain(kind);
  if(!pretrainSlotOK(slot)||view.busy)return;
  pretrainFetching=true;
  const current=()=>page===kind&&rev===pretrainRev&&$(kind+'-slot').value===slot;
  try{
    const data=await api('/api/pretrain'+pretrainQuery(kind,slot));
    if(current()){view.data=data;view.requestError='';renderPretrain(kind)}
  }catch(e){if(current()){view.requestError=e.message;renderPretrain(kind)}}
  finally{
    pretrainFetching=false;
    const sooner=pretrainAgain||!current();pretrainAgain=false;
    wakePretrain(sooner?0:view.data?.active?1500:3500);
  }
}
async function pretrainAction(kind,action){
  if($(kind+'-'+action).disabled)return;
  const view=pretrainViews[kind],slot=$(kind+'-slot').value,payload={kind,slot,action};
  if(action==='start'){
    const settings={};
    for(const field of $(kind+'-settings').querySelectorAll('[name]')){
      const value=field.type==='number'?field.valueAsNumber:field.name==='stake'?+field.value:field.value;
      if(!field.reportValidity())return;
      if(field.type==='number'&&!Number.isFinite(value))throw Error('请输入有效数字');
      if(field.name==='rate'&&value<=0)throw Error('学习率须为有限正数');
      if(field.name==='seed'&&!Number.isSafeInteger(value))throw Error('种子须为安全整数');
      settings[field.name]=value;
    }
    payload.settings=settings;
  }
  view.busy=true;++pretrainRev;renderPretrain(kind);
  try{msg((await api('/api/pretrain',payload)).message)}
  finally{view.busy=false;view.data=null;renderPretrain(kind);wakePretrain()}
}
for(const kind of ['bc','fixed']){
  const input=$(kind+'-slot'),key='balatro:pretrain:'+kind+':slot';
  const view=pretrainViews[kind]={data:null,busy:false,requestError:'',historyKey:null};
  try{const slot=localStorage.getItem(key);if(slot&&pretrainSlotOK(slot))input.value=slot}catch{}
  input.oninput=()=>{
    const slot=input.value;
    if(pretrainSlotOK(slot)){try{localStorage.setItem(key,slot)}catch{}}
    ++pretrainRev;view.data=null;view.requestError='';renderPretrain(kind);wakePretrain(250);
  };
  $(kind+'-settings').querySelector('select').onchange=()=>renderPretrain(kind);
  const actions=kind==='bc'?['start','resume','pause','save','verify']:['start','resume','pause'];
  for(const action of actions)bind(kind+'-'+action,()=>pretrainAction(kind,action));
  bind(kind+'-base',()=>{
    if($(kind+'-base').disabled)return;
    const link=el('a');link.href='/api/pretrain/base'+pretrainQuery(kind,input.value);link.download='';link.click();
  });
  if(kind==='bc')bind('bc-latest',()=>{
    if($('bc-latest').disabled)return;
    const link=el('a');link.href='/api/pretrain/base'+pretrainQuery('bc',input.value)+'&version=latest';link.download='';link.click();
  });
}

bind('transfer',async()=>{
  if(!exp||expKey!==expQuery()||!exp.has_network)throw Error('请先选择已有权重的来源实验');
  const cp=exp.checkpoint,source={back:cp.back,stake:cp.stake,slot:cp.slot},key=expKey;
  const target={back:$('transfer-back').value,stake:+$('transfer-stake').value,slot:$('transfer-slot').value},version=$('transfer-version').value;
  if(source.back===target.back&&source.stake===target.stake&&source.slot===target.slot)throw Error('请选择不同的目标存档');
  expBusy=true;updateForms();
  try{
    const info=await api('/api/experiment?'+new URLSearchParams(target));if(key!==expQuery())return;
    const replace_target=info.revision==null?null:{...target,revision:info.revision};
    const desc=titleOf(target.back,target.stake)+' / '+target.slot;
    if(replace_target&&!confirm('覆盖 '+desc+' 已有的模型（'+fmt(info.checkpoint.games)+' 局）、最佳和记录？来源模型不会修改。取消可改用新实验名。'))return;
    if(!replace_target&&dirtyGroups.size&&!confirm('将使用已保存的来源模型和配方，未保存的编辑不会带入目标。继续？'))return;
    const v=await api('/api/experiment',{action:'transfer',...source,target,version,replace_target});
    selectJob(target);msg(v.message);
  }finally{expBusy=false;updateForms();await refreshExp()}
});
bind('best',()=>{location.href='/api/export'+expQuery()+'&version=best'});
bind('fork',async()=>{
  const newShape=specKey(readSpec())!==specKey(exp.checkpoint.model_spec)&&(!exp.model_locked||$('use-default-shape').checked);
  const dest=prompt((newShape?'新结构从零开始，不复制原模型权重。':'同结构分支将继承当前权重。')+'完整表单将成为工作台默认。请输入未使用的实验名。')?.trim();
  if(dest)await legacyExperiment('fork',{dest});
});
go(location.hash.slice(1));poll();wakeLive();
