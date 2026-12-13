import * as THREE from 'three';
export const MODES=[['3','Full Color'],['9','Full Color (no tex normal)'],['4','Base Color'],['11','Normal Map (WS, Raw Blender Z-up)'],['8','Normal Map (TS)'],['5','Roughness (texture G)'],['6','Metallic (texture B)'],['7','Alpha (texture A)'],['0','Geo Normals (recomputed)'],['1','Depth'],['2','Shaded'],['12','Wireframe'],['13','UV (tile checker)'],['16','Neutral material · normal ON'],['17','Neutral material · normal OFF']];
export function opaque(m){m.transparent=false;m.opacity=1;m.alphaTest=0;m.alphaHash=false;m.alphaToCoverage=false;m.depthWrite=true;m.depthTest=true;m.needsUpdate=true;return m;}
export function ws(original){
 const m=original.clone();m.onBeforeCompile=s=>{
 const marker='#include <normal_fragment_maps>';
 if(!s.fragmentShader.includes(marker))throw Error('WS shader contract changed');
 s.fragmentShader=s.fragmentShader.replace(marker,marker+`
 vec3 worldNormal=inverseTransformDirection(normal,viewMatrix);
 vec3 trainingNormal=normalize(vec3(worldNormal.x,-worldNormal.z,worldNormal.y));
 gl_FragColor=vec4(trainingNormal*.5+.5,1.0);return;`);
 };m.customProgramCacheKey=()=> 'e2e-raw-blender-z-up-r165-v1';m.toneMapped=false;return opaque(m);
}
function neutral(original,on){const m=original.clone();m.map=null;m.color.setRGB(.5,.5,.5);m.roughnessMap=null;m.roughness=.65;m.metalnessMap=null;m.metalness=0;m.aoMap=null;m.emissiveMap=null;m.emissive.setRGB(0,0,0);if(!on)m.normalMap=null;return opaque(m);}
// Inspect the stored channel in its original texture coordinates. The fallback
// is the real GLB factor; no synthetic texture or generic grey default is used.
function channel(tex,swizzle,value){
 tex?.updateMatrix();const uv=tex?.channel||0;
 return new THREE.ShaderMaterial({uniforms:{uMap:{value:tex},uHasMap:{value:!!tex},uValue:{value},uTransform:{value:tex?.matrix.clone()||new THREE.Matrix3()}},
 vertexShader:`${uv?'attribute vec2 uv'+uv+';':''} varying vec2 vUV;void main(){vUV=(uTransform*vec3(${uv?'uv'+uv:'uv'},1.)).xy;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`.replace('varying vec2','uniform mat3 uTransform; varying vec2'),
 fragmentShader:`uniform sampler2D uMap;uniform bool uHasMap;uniform float uValue;varying vec2 vUV;void main(){float v=uHasMap?texture2D(uMap,vUV).${swizzle}:uValue;gl_FragColor=vec4(v,v,v,1.);}`,
 side:THREE.DoubleSide,toneMapped:false});
}
function tangent(tex){
 if(!tex)return new THREE.MeshBasicMaterial({color:0x222222});
 const m=channel(tex,'r',.5);m.fragmentShader=`uniform sampler2D uMap;varying vec2 vUV;void main(){gl_FragColor=vec4(texture2D(uMap,vUV).rgb,1.);}`;return m;
}
function uvMaterial(){return new THREE.ShaderMaterial({vertexShader:'varying vec2 vUV;void main(){vUV=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:'varying vec2 vUV;void main(){vec2 f=fract(vUV),cell=floor(vUV);float parity=mod(cell.x+cell.y,2.);vec2 g=abs(fract(vUV*8.)-.5);float grid=smoothstep(.45,.5,max(g.x,g.y))*.25;gl_FragColor=vec4(f.x,f.y,mix(.15,.85,parity)+grid,1.);}',side:THREE.DoubleSide,toneMapped:false});}
export function prepare(root){
 const records=[];root.traverse(mesh=>{
 if(!mesh.isMesh)return;
 const isArray=Array.isArray(mesh.material);const sources=isArray?mesh.material:[mesh.material];
 const alpha=sources.map(m=>m.opacity);sources.forEach(opaque); // MUST precede all clones.
 const geometry=mesh.geometry,normalGeometry=geometry.clone();normalGeometry.computeVertexNormals();
 const maps=sources.map((m,j)=>{
  const no=m.clone();no.normalMap=null;
  const geo=new THREE.MeshStandardMaterial({side:m.side});
  return {'3':m,'9':no,'11':ws(m),'8':tangent(m.normalMap),
   '4':new THREE.MeshBasicMaterial({map:m.map,color:m.color.clone(),side:m.side,toneMapped:false}),
   '5':channel(m.roughnessMap,'g',m.roughness),'6':channel(m.metalnessMap,'b',m.metalness),
   '7':channel(m.map,'a',alpha[j]),'0':ws(geo),'2':new THREE.MeshStandardMaterial({color:0xffffff,metalness:.05,roughness:.2,side:m.side}),
   '12':new THREE.MeshBasicMaterial({wireframe:true,color:0xffffff,side:THREE.DoubleSide}),'13':uvMaterial(),
   '16':neutral(m,true),'17':neutral(m,false)};
 });
 records.push({mesh,geometry,normalGeometry,sources,maps,isArray,alpha});
 });return records;
}
export function apply(records,mode,depth){for(const r of records){r.mesh.geometry=mode==='0'?r.normalGeometry:r.geometry;const mats=r.maps.map(m=>mode==='1'?depth:m[mode]);r.mesh.material=r.isArray?mats:mats[0];r.mesh.visible=mode!=='8'||r.sources.some(m=>m.normalMap);}}
export function depthMaterial(){return new THREE.ShaderMaterial({uniforms:{uFar:{value:3}},vertexShader:'varying float vDepth;void main(){vec4 mv=modelViewMatrix*vec4(position,1.);vDepth=-mv.z;gl_Position=projectionMatrix*mv;}',fragmentShader:'varying float vDepth;uniform float uFar;void main(){float t=clamp(vDepth/uFar,0.,1.);vec3 c=clamp(vec3(1.5)-abs(4.*t-vec3(3.,2.,1.)),0.,1.);gl_FragColor=vec4(c,1.);}',side:THREE.DoubleSide,toneMapped:false});}
export function dispose(root,records=[]){
 const resources=new Set(),images=new Set();function collect(v){if(!v)return;if(Array.isArray(v)){v.forEach(collect);return;}if(resources.has(v))return;
 if(v.isTexture||v.isMaterial||v.isBufferGeometry)resources.add(v);
 if(v.isTexture&&v.image?.close)images.add(v.image);
 if(v.isMaterial){Object.values(v).forEach(x=>{if(x?.isTexture)collect(x);});Object.values(v.uniforms||{}).forEach(x=>collect(x.value));}}
 root?.traverse(n=>{collect(n.geometry);collect(n.material);});records.forEach(r=>{collect(r.geometry);collect(r.normalGeometry);r.maps.forEach(m=>Object.values(m).forEach(collect));});resources.forEach(x=>x.dispose());images.forEach(x=>x.close());
}
