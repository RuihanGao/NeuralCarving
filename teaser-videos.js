const section=document.querySelector('#diverse-geometry');
const clips=[...section.querySelectorAll('video')],leader=clips[0],toggle=section.querySelector('.teaser-toggle'),seek=section.querySelector('.teaser-progress'),status=section.querySelector('.teaser-status');
let intended=true,visible=false,running=false,position=0,action=0,fullVideo=null,pending=false;
for(const v of clips){v.muted=true;v.defaultMuted=true;v.playsInline=true;}
function pause(){running=false;clips.forEach(v=>{v.pause();v.playbackRate=1});toggle.textContent='Play all'}
function waitFor(v,event,condition){if(condition())return Promise.resolve();return new Promise((resolve,reject)=>{const timeout=setTimeout(()=>finish(new Error('Video timed out')),15000);function finish(error){clearTimeout(timeout);v.removeEventListener(event,check);v.removeEventListener('error',fail);error?reject(error):resolve()}function check(){if(condition())finish()}function fail(){finish(new Error('Video failed'))}v.addEventListener(event,check);v.addEventListener('error',fail)})}
async function alignAndPlay(time=position){
 const token=++action;pending=true;position=time;pause();seek.value=time;
 try{
  await Promise.all(clips.map(v=>waitFor(v,'loadedmetadata',()=>v.readyState>=1)));
  if(token!==action)return;
  await Promise.all(clips.map(async v=>{if(Math.abs(v.currentTime-time)>.015)v.currentTime=time;await waitFor(v,'seeked',()=>!v.seeking)}));
  if(token!==action||!intended||!visible||document.hidden||fullVideo)return;
  await Promise.all(clips.map(v=>v.play()));
  if(token!==action)return;
  running=true;toggle.textContent='Pause all';status.textContent='Playing together · '+(time<6?'object rotation':'moving light');
 }catch(e){if(token===action){pause();status.textContent='Press Play all to retry synchronized playback.'}}
 finally{if(token===action)pending=false}
}
function jump(t){intended=true;alignAndPlay(t)}
toggle.onclick=()=>{if(running){position=leader.currentTime;intended=false;action++;pending=false;pause();status.textContent='Paused'}else{intended=true;alignAndPlay(position)}};
section.querySelector('.teaser-rotation').onclick=()=>jump(0);section.querySelector('.teaser-relighting').onclick=()=>jump(6);seek.oninput=()=>jump(Number(seek.value));
leader.addEventListener('ended',()=>{if(!fullVideo&&intended)jump(0)});
for(const v of clips)v.addEventListener('error',()=>{action++;pending=false;intended=false;pause();status.textContent='A video could not load. Reload the page to retry.'});
setInterval(()=>{
 if(!running||pending||fullVideo||clips.some(v=>v.seeking))return;
 position=leader.currentTime;seek.value=position;status.textContent='Playing together · '+(position<6?'object rotation':'moving light');
 if(clips.some(v=>v.readyState<3)||clips.slice(1).some(v=>Math.abs(v.currentTime-position)>.18)){alignAndPlay(position);return}
 for(const v of clips.slice(1)){const delta=v.currentTime-position;v.playbackRate=Math.abs(delta)<.025?1:delta>0?.97:1.03}
},150);
function suspend(){if(running)position=leader.currentTime;action++;pending=false;pause()}
new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;if(fullVideo)return;if(!visible)suspend();else if(intended&&!running&&!pending)alignAndPlay(position)},{threshold:.05}).observe(section);
document.addEventListener('visibilitychange',()=>{if(fullVideo)return;if(document.hidden)suspend();else if(intended&&visible)alignAndPlay(position)});
function leaveFullscreen(){if(!fullVideo)return;const v=fullVideo;position=v.currentTime>=11.95?0:v.currentTime;intended=!v.paused;v.controls=false;v.loop=false;fullVideo=null;visible=section.getBoundingClientRect().bottom>0&&section.getBoundingClientRect().top<innerHeight;alignAndPlay(position)}
document.addEventListener('fullscreenchange',()=>{if(!document.fullscreenElement)leaveFullscreen()});
for(const v of clips)v.addEventListener('webkitendfullscreen',leaveFullscreen);
for(const b of section.querySelectorAll('.teaser-fullscreen'))b.onclick=async()=>{
 const v=b.closest('.teaser-card').querySelector('video');position=running?leader.currentTime:position;fullVideo=v;action++;pending=false;pause();v.controls=true;v.loop=true;
 try{if(v.requestFullscreen)await v.requestFullscreen();else if(v.webkitEnterFullscreen)v.webkitEnterFullscreen();else throw Error('Unavailable');if(Math.abs(v.currentTime-position)>.015)v.currentTime=position;if(intended)await v.play()}
 catch(e){v.controls=false;v.loop=false;fullVideo=null;alignAndPlay(position);status.textContent='Fullscreen is unavailable in this browser.'}
};
window.teaserPlayback={get running(){return running},get times(){return clips.map(v=>v.currentTime)},jump};
for(const b of section.querySelectorAll('.teaser-reference'))b.onclick=()=>{const im=b.querySelector('img'),dialog=document.querySelector('dialog');dialog.querySelector('img').src=im.src;dialog.querySelector('img').alt=im.alt;dialog.querySelector('p').textContent=im.alt;dialog.showModal()};
