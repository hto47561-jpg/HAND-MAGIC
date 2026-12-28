const CDN='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL='https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const $=id=>document.getElementById(id);
const video=$('video'),hc=$('hand'),hx=hc.getContext('2d'),fc=$('fx'),g=fc.getContext('2d');
const HOLD=600, FNAMES=['親指','人差し指','中指','薬指','小指'];
const FX={orb:'エネルギー弾',wave:'エネルギー波',bolt:'雷撃',slash:'斬撃',blast:'大爆発',shield:'バリア',ultimate:'究極奥義',fire:'火炎'};
const M=(name,type,fingers,fx,color,power,cd,cost)=>({id:crypto.randomUUID?.()??String(Math.random()),name,type,fingers,fx,color,power,cd,cost});
const defaults=()=>[
 M('エネルギー弾','one','*0000','orb','#3df5e0',4,1.5,10),
 M('エネルギー波','one','11111','wave','#4d8dff',5,2.5,20),
 M('雷撃','one','*1000','bolt','#ffe93d',6,3,20),
 M('斬撃','one','*1100','slash','#ff4d6d',5,2,15),
 M('巨大爆発','combine','*****','blast','#ff8a1f',8,6,40),
 M('バリア','spread','*****','shield','#56ffa0',5,5,25),
 M('究極奥義','seal','*****','ultimate','#c46bff',10,15,80)];
let moves; try{moves=JSON.parse(localStorage.getItem('moves'))}catch{}
if(!Array.isArray(moves))moves=defaults();
const persist=()=>{try{localStorage.setItem('moves',JSON.stringify(moves))}catch{}render()};

// ---- 姿勢判定 ----
const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y,(a.z||0)-(b.z||0));
function angle(a,b,c){const u=[a.x-b.x,a.y-b.y,a.z-b.z],v=[c.x-b.x,c.y-b.y,c.z-b.z];
 const d=(u[0]*v[0]+u[1]*v[1]+u[2]*v[2])/(Math.hypot(...u)*Math.hypot(...v)||1);
 return Math.acos(Math.max(-1,Math.min(1,d)))*180/Math.PI}
function analyze(lm,w,aspect){ // w: 3D座標
 const thumb=angle(w[2],w[3],w[4])>145&&dist(w[4],w[17])>dist(w[3],w[17])&&dist(w[4],w[5])>dist(w[5],w[9])*1.4;
 const up=[5,9,13,17].map(m=>angle(w[m],w[m+1],w[m+3])>150&&dist(w[0],w[m+3])>dist(w[0],w[m+1]));
 const p=lm.map(q=>({x:q.x*aspect,y:q.y}));
 const size=dist(p[0],p[9]);
 return {lm,p,size,bits:[thumb,...up].map(Number).join(''),
  pinch:dist(w[4],w[8])<dist(w[0],w[9])*.3,
  center:{x:(p[0].x+p[5].x+p[17].x)/3,y:(p[0].y+p[5].y+p[17].y)/3}}}
function match(hands){
 if(!hands.length)return null;
 if(hands.length===2){const [a,b]=hands,s=(a.size+b.size)/2,d=dist(a.center,b.center)/s;
  let two=null;
  if(dist(a.p[8],b.p[8])<s*.45&&dist(a.p[4],b.p[4])<s*.45&&dist(a.p[0],b.p[0])>s*1.1)two='seal';
  else if(d<1.3)two='combine';
  else if(d>3&&a.bits==='11111'&&b.bits==='11111')two='spread';
  if(two){const m=moves.findLast(m=>m.type===two);return m?{move:m,hands}:null}}
 const score=m=>m.type==='pinch'?9:[...m.fingers].filter(c=>c!=='*').length;
 const list=moves.filter(m=>m.type==='one'||m.type==='pinch').reverse().sort((a,b)=>score(b)-score(a));
 for(const m of list)for(const h of hands)
  if(m.type==='pinch'?h.pinch&&h.bits.slice(2)==='111':[...m.fingers].every((c,i)=>c==='*'||c===h.bits[i]))return{move:m,hands:[h]};
 return null}

// ---- 発動制御 ----
let energy=100,cand=null,since=0,seen=0,fired=null,lock=0; const ready={};
function judge(res,now){
 const id=res?.move.id??null;
 if(id===cand)seen=now; else if(now-seen>150){cand=id;since=now;seen=now;fired=null}
 const m=moves.find(m=>m.id===cand); let prog=0,why='';
 if(m&&id===cand){
  if(fired===cand)why='一度手の形を崩してください';
  else if(now<(ready[m.id]||0))why='クールダウン中',since=now;
  else if(energy<m.cost)why='エネルギー不足',since=now;
  else{prog=Math.min(1,(now-since)/HOLD);
   if(prog>=1&&now>lock){fired=cand;lock=now+1000;ready[m.id]=now+m.cd*1000;energy-=m.cost;cast(m,res.hands)}}}
 $('pose').textContent=m?m.name:'未認識';$('hold').value=prog;return why}

// ---- カメラと認識 ----
let landmarker,loading,links=[],stream,facing='user',lastT=-1,result=null,useCPU=false;
const ai=t=>$('ai').textContent=t;
function loadModel(){
 if(landmarker){ai('手の認識：動作中');return}
 if(loading)return;
 ai('手の認識：読み込み中…（初回は時間がかかります）');
 loading=(async()=>{
  const {HandLandmarker,FilesetResolver}=await import(CDN+'/vision_bundle.mjs');
  links=HandLandmarker.HAND_CONNECTIONS;
  const fs=await FilesetResolver.forVisionTasks(CDN+'/wasm');
  const make=delegate=>HandLandmarker.createFromOptions(fs,{baseOptions:{modelAssetPath:MODEL,delegate},runningMode:'VIDEO',numHands:2,minHandDetectionConfidence:.6,minTrackingConfidence:.5});
  landmarker=useCPU?await make('CPU'):await make('GPU').catch(()=>make('CPU'));
  ai('手の認識：動作中')
 })().catch(e=>ai(`MediaPipeエラー：手の認識を読み込めません。通信を確認し、カメラを入れ直すか再読み込みしてください［${e.message}］`)).finally(()=>loading=null)}
// camera.js からの通知
function onStart(){stream=cam.stream;facing=cam.facing;lastT=-1;loadModel()}
addEventListener('camstart',onStart);
addEventListener('camstop',()=>{stream=null;result=null;cand=null;hx.clearRect(0,0,hc.width,hc.height);$('pose').textContent='未認識';$('detail').textContent='手 0';$('hold').value=0});
$('cam').addEventListener('click',()=>{try{audio()}catch(e){console.warn(e)}});
if(window.cam?.stream&&!video.paused)onStart();
function detect(now){
 if(!stream||!landmarker||video.paused||video.readyState<2||!video.videoWidth)return;
 if(video.currentTime!==lastT){lastT=video.currentTime;
  let r;try{r=landmarker.detectForVideo(video,now)}catch(e){
   console.error(e);landmarker.close();landmarker=null;
   if(!useCPU){useCPU=true;loadModel()}else ai(`MediaPipeエラー：認識に失敗［${e.message}］`);return}
  const aspect=video.videoWidth/video.videoHeight;
  const hands=r.landmarks.map((lm,i)=>analyze(lm,r.worldLandmarks[i],aspect));
  result={hands,res:match(hands)};
  hx.clearRect(0,0,hc.width,hc.height);hx.lineWidth=3;hx.strokeStyle='#3df5e0';hx.fillStyle='#ff3d81';
  for(const h of hands){const P=i=>[h.lm[i].x*hc.width,h.lm[i].y*hc.height];
   for(const l of links){hx.beginPath();hx.moveTo(...P(l.start));hx.lineTo(...P(l.end));hx.stroke()}
   h.lm.forEach((_,i)=>{hx.beginPath();hx.arc(...P(i),4,0,7);hx.fill()})}}
 if(!result)return;
 const why=judge(result.res,now);
 $('detail').textContent=`手 ${result.hands.length}　`+result.hands.map(h=>`指${[...h.bits].filter(c=>c==='1').length}本`).join(' / ')+(why?`　${why}`:'')}

// ---- 音 ----
let ac;
function audio(){ac??=new (window.AudioContext||window.webkitAudioContext)();ac.resume()}
function sound(m){
 const t=ac.currentTime,d=.4+m.power*.12,out=ac.createGain();out.connect(ac.destination);
 out.gain.setValueAtTime(.35,t);out.gain.exponentialRampToValueAtTime(.001,t+d);
 const o=ac.createOscillator();o.type={bolt:'square',slash:'triangle',shield:'sine'}[m.fx]||'sawtooth';
 const f={bolt:900,slash:1800,shield:300,wave:200,ultimate:60}[m.fx]||140;
 o.frequency.setValueAtTime(f,t);o.frequency.exponentialRampToValueAtTime(m.fx==='shield'||m.fx==='ultimate'?f*8:f/4,t+d);
 o.connect(out);o.start(t);o.stop(t+d);
 const buf=ac.createBuffer(1,ac.sampleRate*d,ac.sampleRate),a=buf.getChannelData(0);
 for(let i=0;i<a.length;i++)a[i]=(Math.random()*2-1)*(1-i/a.length)**2;
 const n=ac.createBufferSource();n.buffer=buf;n.connect(out);n.start(t)}

// ---- 演出 ----
let effects=[],parts=[],shake=0;
const rnd=(a,b)=>a+Math.random()*(b-a);
function resize(){fc.width=innerWidth;fc.height=innerHeight}addEventListener('resize',resize);resize();
function cast(m,hands){
 const r=$('stage').getBoundingClientRect(),a=video.videoWidth/video.videoHeight;
 const cx=hands.reduce((s,h)=>s+h.center.x,0)/hands.length/a,cy=hands.reduce((s,h)=>s+h.center.y,0)/hands.length;
 const x=r.left+(facing==='user'?1-cx:cx)*r.width,y=r.top+cy*r.height;
 effects.push({m,x,y,t:performance.now(),dur:700+m.power*130});
 for(let i=0;i<m.power*30;i++){const q=rnd(0,7),v=rnd(2,4+m.power*1.5);
  parts.push({x,y,vx:Math.cos(q)*v,vy:Math.sin(q)*v-(m.fx==='fire'?4:0),life:1,c:m.color,s:rnd(2,6)})}
 shake=m.power*3;sound(m);
 const t=$('title');t.textContent=m.name;t.style.textShadow=`0 0 30px ${m.color},0 0 70px ${m.color}`;t.style.color=m.color;
 t.classList.remove('on');void t.offsetWidth;t.classList.add('on');
 const li=document.createElement('li');li.textContent=`${new Date().toLocaleTimeString('ja-JP')} ${m.name}（威力${m.power}）`;
 $('log').prepend(li);if($('log').children.length>20)$('log').lastChild.remove()}
const line=(pts,w,c)=>{g.beginPath();pts.forEach((p,i)=>i?g.lineTo(...p):g.moveTo(...p));g.lineWidth=w;g.strokeStyle=c;g.stroke()};
const ring=(x,y,r,w,c)=>{g.beginPath();g.arc(x,y,Math.max(0,r),0,7);g.lineWidth=w;g.strokeStyle=c;g.stroke()};
const glow=(x,y,r,c)=>{r=Math.max(1,r);const q=g.createRadialGradient(x,y,0,x,y,r);q.addColorStop(0,'#fff');q.addColorStop(.3,c);q.addColorStop(1,'transparent');g.fillStyle=q;g.beginPath();g.arc(x,y,r,0,7);g.fill()};
const zap=(x1,y1,x2,y2,c)=>{const pts=[[x1,y1]];for(let i=1;i<12;i++)pts.push([x1+(x2-x1)*i/12+rnd(-30,30),y1+(y2-y1)*i/12+rnd(-20,20)]);pts.push([x2,y2]);line(pts,10,c);line(pts,3,'#fff')};
function draw(now){
 const W=fc.width,H=fc.height,D=Math.hypot(W,H);
 g.clearRect(0,0,W,H);g.globalCompositeOperation='lighter';
 effects=effects.filter(e=>now-e.t<e.dur);
 for(const {m,x,y,t,dur} of effects){const k=(now-t)/dur,c=m.color,s=m.power,f=1-k;
  g.globalAlpha=f*.25;g.fillStyle=c;g.fillRect(0,0,W,H);g.globalAlpha=Math.min(1,f*2);
  ring(x,y,k*D,s*3*f,c);
  if(m.fx==='orb'){const ox=x+(W/2-x)*k,oy=y+(H/2-y)*k;glow(ox,oy,s*15+k*k*s*60,c)}
  if(m.fx==='wave'){for(let i=0;i<4;i++)ring(x,y,(k*1.5-i*.15)*D*.6,s*4,c);line([[x,y],[W/2,-50]],s*25*f,c);line([[x,y],[W/2,-50]],s*7*f,'#fff')}
  if(m.fx==='bolt')for(let i=0;i<s;i++)zap(rnd(0,W),0,x+rnd(-80,80),y,c);
  if(m.fx==='slash')for(let i=0;i<4;i++){const p=Math.min(1,Math.max(0,k*4-i*.6)),yy=H*(.15+.2*i),d=i%2?1:-1;if(p)line([[W/2-d*W/2,yy-d*H*.2],[W/2-d*W/2+d*W*p,yy-d*H*.2+d*H*.4*p]],s*4*f,c)}
  if(m.fx==='blast'||m.fx==='ultimate'){glow(x,y,k*D*.7,c);for(let i=0;i<3;i++)ring(x,y,(k-i*.1)*D,20*f,'#fff')}
  if(m.fx==='shield'){const R=Math.min(W,H)*.4;for(let j=0;j<3;j++){const pts=[];for(let i=0;i<7;i++){const q=i*Math.PI/3+k*3*(j%2?1:-1);pts.push([W/2+Math.cos(q)*R*(1-j*.2),H/2+Math.sin(q)*R*(1-j*.2)])}line(pts,8,c)}glow(W/2,H/2,R,c+'55')}
  if(m.fx==='ultimate'){for(let i=0;i<24;i++){const q=i*Math.PI/12+k*4;line([[x,y],[x+Math.cos(q)*D,y+Math.sin(q)*D]],12*f,i%2?c:'#fff')}for(let i=0;i<5;i++)zap(rnd(0,W),0,rnd(0,W),H,c)}
  if(m.fx==='fire')for(let i=0;i<s*3;i++)glow(rnd(0,W),H-rnd(0,H*.6*f),rnd(20,70)*f,c);
  g.globalAlpha=1}
 parts=parts.filter(p=>(p.life-=.018)>0).slice(-800);
 for(const p of parts){p.x+=p.vx;p.y+=p.vy;g.globalAlpha=p.life;g.fillStyle=p.c;g.fillRect(p.x,p.y,p.s,p.s)}
 g.globalAlpha=1;
 const still=matchMedia('(prefers-reduced-motion:reduce)').matches;
 $('app').style.transform=shake>.5&&!still?`translate(${rnd(-shake,shake)}px,${rnd(-shake,shake)}px)`:'';shake*=.91}
let prev=performance.now();
function loop(now){
 energy=Math.min(100,energy+Math.max(0,now-prev)/1000*8);prev=now;
 $('meter').value=energy;$('en').textContent=Math.floor(energy);
 try{detect(now)}catch(e){console.error(e)}
 draw(now);requestAnimationFrame(loop)}

// ---- 技の編集 ----
let editing=null;
for(const k in FX)$('fFx').add(new Option(FX[k],k));
FNAMES.forEach((n,i)=>{const l=document.createElement('label'),s=document.createElement('select');s.id='f'+i;
 [['1','伸ばす'],['0','曲げる'],['*','不問']].forEach(([v,t])=>s.add(new Option(t,v)));l.append(n,s);$('fingers').append(l)});
function shapeText(m){return m.type==='one'?FNAMES.filter((_,i)=>m.fingers[i]==='1').join('・')||'グー':{pinch:'指で輪（OK）',combine:'両手を合わせる',spread:'両手を広げる',seal:'三角の印'}[m.type]}
function render(){$('moves').replaceChildren(...moves.map(m=>{const li=document.createElement('li'),b=document.createElement('button'),s=document.createElement('span');
 b.textContent=m.name;s.textContent=shapeText(m);b.append(s);b.style.setProperty('--c',m.color);b.onclick=()=>edit(m);li.append(b);return li}))}
const FIELDS={fName:'name',fType:'type',fFx:'fx',fColor:'color',fPow:'power',fCd:'cd',fCost:'cost'};
function edit(m){editing=m;for(const [el,k] of Object.entries(FIELDS))$(el).value=m[k];[...m.fingers].forEach((c,i)=>$('f'+i).value=c);$('ed').show()}
$('add').onclick=()=>edit(M('新しい技','one','11001','fire','#ff6a00',5,3,20));
$('reset').onclick=()=>{if($('reset').dataset.ok){moves=defaults();persist();delete $('reset').dataset.ok;$('reset').textContent='初期状態に戻す'}else{$('reset').dataset.ok=1;$('reset').textContent='もう一度押すと戻します'}};
$('rec').onclick=()=>{if(!stream){$('rec').textContent='先にカメラをONにしてください';return}
 let n=3;const tick=()=>{if(n){$('rec').textContent=`手を構えて… ${n--}`;setTimeout(tick,1000);return}
  const h=result?.hands[0];if(h){$('fType').value='one';[...h.bits].forEach((c,i)=>$('f'+i).value=c)}
  $('rec').textContent=h?'記録しました（もう一度記録できます）':'手が見えません。もう一度'};tick()};
$('save').onclick=()=>{const m={...editing};for(const [el,k] of Object.entries(FIELDS))m[k]=$(el).value;
 m.name=m.name.trim()||'無名の技';m.power=Math.min(10,Math.max(1,+m.power||5));m.cd=Math.max(.5,+m.cd||1);m.cost=Math.min(100,Math.max(0,+m.cost||0));
 m.fingers=[0,1,2,3,4].map(i=>$('f'+i).value).join('');
 const i=moves.findIndex(x=>x.id===m.id);i<0?moves.push(m):moves[i]=m;persist();$('ed').close()};
$('del').onclick=()=>{moves=moves.filter(x=>x.id!==editing.id);persist();$('ed').close()};
$('close').onclick=()=>$('ed').close();
render();requestAnimationFrame(loop);
