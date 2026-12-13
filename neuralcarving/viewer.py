import pathlib,base64,json,hashlib,argparse
p=argparse.ArgumentParser(description='Build a self-contained paired mesh inspector')
p.add_argument('--pairs',type=pathlib.Path,required=True,help='JSON list of [label,left GLB,right GLB]')
p.add_argument('--out',type=pathlib.Path,required=True)
a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=False)
V=pathlib.Path(__file__).resolve().parents[1]/'viewer';vendor=V/'vendor/three';sources={}
pairs=[(label,pathlib.Path(left),pathlib.Path(right)) for label,left,right in json.loads(a.pairs.read_text())]
def data(p):
 s=p.read_text();sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 if p.name=='GLTFLoader.js':s=s.replace("'../utils/BufferGeometryUtils.js'",json.dumps(data(vendor/'examples/jsm/utils/BufferGeometryUtils.js')))
 return 'data:text/javascript;base64,'+base64.b64encode(s.encode()).decode()
imports={'three':data(vendor/'build/three.module.js'),'controls':data(vendor/'examples/jsm/controls/OrbitControls.js'),'loader':data(vendor/'examples/jsm/loaders/GLTFLoader.js'),'materials':data(V/'materials.js')}
models=[]
for label,left,right in pairs:
 models.append({'label':label,'assets':[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'base64':base64.b64encode(p.read_bytes()).decode()} for p in [left,right]]})
html='''<!doctype html><meta charset="utf-8"><title>NeuralCarving mesh inspector</title>
<style>body{margin:0;font:15px system-ui;background:#eef0f3;color:#17202c}header{padding:16px}select{padding:8px;margin-right:10px}main{display:flex;height:70vh}.pane{width:50%;position:relative}.caption{position:absolute;top:8px;left:12px;z-index:1;background:#ffffffcf;padding:7px}canvas{width:100%;height:100%;display:block}#status{padding:12px;word-break:break-all}details{padding:16px}img{max-width:90vw}</style>
<header><b>NeuralCarving mesh inspector</b> · offline / no server / OPAQUE policy<br><select id="pair"></select><select id="mode"></select><button id="reset">Reset camera</button></header><main><div class="pane"><span class="caption">Before / first reference</span></div><div class="pane"><span class="caption">After / second reference</span></div></main><div id="status">Loading…</div>
<script type="importmap">IMPORTS</script><script id="models" type="application/json">MODELS</script>
<script type="module">
import * as THREE from 'three';import{OrbitControls}from'controls';import{GLTFLoader}from'loader';import{MODES,prepare,apply,depthMaterial,dispose}from'materials';
const models=JSON.parse(document.querySelector('#models').textContent),select=document.querySelector('#pair'),mode=document.querySelector('#mode'),status=document.querySelector('#status');
models.forEach((m,i)=>select.add(new Option(m.label,i)));MODES.forEach(([v,n])=>mode.add(new Option(n,v)));mode.value='3';
const loader=new GLTFLoader(),panes=[...document.querySelectorAll('.pane')].map(el=>{const scene=new THREE.Scene();scene.background=new THREE.Color(0xe6e8eb);const camera=new THREE.PerspectiveCamera(40,1,.001,1000);const renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));el.appendChild(renderer.domElement);scene.add(new THREE.HemisphereLight(0xffffff,0x333344,2));const light=new THREE.DirectionalLight(0xffffff,3);light.position.set(2,4,3);scene.add(light);const controls=new OrbitControls(camera,renderer.domElement);return{el,scene,camera,renderer,controls,root:null,records:[],depth:depthMaterial()}});
let syncing=false;panes.forEach((p,i)=>p.controls.addEventListener('change',()=>{if(syncing)return;syncing=true;const q=panes[1-i];q.camera.position.copy(p.camera.position);q.camera.quaternion.copy(p.camera.quaternion);q.controls.target.copy(p.controls.target);q.controls.update();syncing=false}));
function reset(){const box=new THREE.Box3().setFromObject(panes[0].root),center=box.getCenter(new THREE.Vector3()),size=box.getSize(new THREE.Vector3()).length();panes.forEach(p=>{p.controls.target.copy(center);p.camera.position.copy(center).add(new THREE.Vector3(1,.55,1.6).multiplyScalar(size));p.camera.near=size/1000;p.camera.far=size*30;p.camera.updateProjectionMatrix();p.controls.update()})}
function showMode(){panes.forEach(p=>{apply(p.records,mode.value,p.depth);p.renderer.outputColorSpace=['11','8','5','6','7','0'].includes(mode.value)?THREE.LinearSRGBColorSpace:THREE.SRGBColorSpace;p.renderer.toneMapping=THREE.NoToneMapping});window.__baseline.mode=mode.value;}
async function load(){window.__baseline={ready:false,mode:mode.value};const m=models[Number(select.value)];for(let i=0;i<2;i++){const p=panes[i];if(p.root){p.scene.remove(p.root);dispose(p.root,p.records)}const bytes=Uint8Array.from(atob(m.assets[i].base64),c=>c.charCodeAt(0));const gltf=await loader.parseAsync(bytes.buffer,'');p.root=gltf.scene;p.scene.add(p.root);p.records=prepare(p.root)}reset();showMode();status.textContent=m.assets.map(x=>x.path+' | SHA256 '+x.sha256).join(' ←→ ');window.__baseline.ready=true;window.__baseline.meshes=panes.map(p=>p.records.length)}
select.onchange=()=>load().catch(e=>{status.textContent=e.stack;throw e});mode.onchange=showMode;document.querySelector('#reset').onclick=reset;
function animate(){requestAnimationFrame(animate);panes.forEach(p=>{const w=p.el.clientWidth,h=p.el.clientHeight;p.renderer.setSize(w,h,false);p.camera.aspect=w/h;p.camera.updateProjectionMatrix();p.renderer.render(p.scene,p.camera)})}animate();await load();
</script>'''.replace('IMPORTS',json.dumps({'imports':imports})).replace('MODELS',json.dumps(models))
(out/'inspector.html').write_text(html);(out/'provenance.json').write_text(json.dumps({'source_helpers':sources,'policy':'Existing approved OPAQUE materials.js, no source edits; self-contained data-URI modules/GLBs; no network or server','models':[{**x,'assets':[{k:v for k,v in a.items() if k!='base64'} for a in x['assets']]} for x in models]},indent=2));print('offline inspector bytes',len(html))
