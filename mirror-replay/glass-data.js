import * as T from 'three'
import { ensure, unpack, row } from './measure.js'

export { ensure, row, unpack }
export const bit = (values, i) => values[i >> 3] >> (i & 7) & 1
export const pixelCount = 48*28
export const at = (brain, f, a, i) => f >= 0 ? bit(brain.forecast,(f*5+a)*pixelCount+i) : 0
export const effectAt = (brain, f, i) => f>=0 && (
  at(brain,f,0,i)+at(brain,f,1,i)+at(brain,f,2,i)+at(brain,f,3,i))%4 !== 0

export async function load(name) {
  const node=document.getElementById('evidence-'+name)
  ensure(node,'Missing trial '+name)
  const bytes=Uint8Array.from(atob(node.textContent),ch=>ch.charCodeAt(0))
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
  const raw=await new Response(stream).arrayBuffer()
  const sum=await crypto.subtle.digest('SHA-256',raw)
  const id=Array.from(new Uint8Array(sum),b=>b.toString(16).padStart(2,'0')).join('')
  ensure(id===node.dataset.sha,'Changed data in '+name)
  return JSON.parse(new TextDecoder().decode(raw),unpack)
}

export function armature(g) {
  const root = new T.Group(), nodes = [], joints = [], parts = []
  const delta = new T.Quaternion()
  function add(spec,parent) {
    const object=new T.Group()
    object.position.fromArray(spec.xyz)
    object.quaternion.fromArray(spec.rotation)
    parent.add(object)
    return object
  }
  for(const [i,v] of g.bodies.entries()){
    const object=add(v,i?nodes[v.parent]:root)
    object.name=v.name
    if(v.joint>=0) joints.push({id:v.joint,axis:new T.Vector3(...v.axis),rest:object.quaternion.clone(),object})
    nodes.push(object)
  }
  for(const spec of g.shapes) parts.push({spec,object:add(spec,nodes[spec.body])})
  function set(trial,tick){
    const q=row(trial.pose,Math.floor(tick/g.stride))
    ensure(q.length===12,'Missing movement sample')
    for(const {id,axis,rest,object} of joints) object.quaternion.copy(rest).multiply(delta.setFromAxisAngle(axis,q[id]))
    root.updateMatrixWorld(true)
  }
  return {root,nodes,parts,set}
}

export function ray(g,opt,pixel) {
  const x=pixel%g.width+.5-g.width/2, y=g.height/2-Math.floor(pixel/g.width)-.5
  const v=arr=>new T.Vector3(...arr)
  const n=v(opt.face), eye=v(opt.eye), [axis,right,up]=opt.axes.map(v)
  const incoming=axis.addScaledVector(right,x*opt.step).addScaledVector(up,y*opt.step).normalize()
  const glass=v(g.center).sub(eye).dot(n)/incoming.dot(n)
  const surface=eye.clone().addScaledVector(incoming,glass)
  const outgoing=incoming.clone().reflect(n)
  const mirror=v(opt.bounce)
  ensure(mirror.addScaledVector(outgoing,glass).distanceTo(surface)<1e-10,'Reflection failed')
  return {eye,surface,glass,outgoing}
}

export function shellBuffers(g) {
  const all={}
  for(const [id,{v,f}] of Object.entries(g.shells)){
    const b=new T.BufferGeometry()
    b.setAttribute('position',new T.BufferAttribute(v,3))
    b.setIndex(new T.BufferAttribute(f,1))
    b.computeVertexNormals()
    all[id]=b
  }
  return all
}

export function attach(arm,buffers,materials) {
  return arm.parts.map(({spec,object})=>{
    const shape=new T.Mesh(buffers[spec.mesh],materials[spec.motor?1:0])
    shape.castShadow=shape.receiveShadow=true
    shape.userData.id=spec.id
    object.add(shape)
    return shape
  })
}

function tabletop(g,light) {
  const {surface,glass,outgoing}=light
  if(outgoing.z>=0)return Infinity
  const length=(g.floor-surface.z)/outgoing.z
  const [w,h]=g.tabletop
  if(length+glass>6 || Math.abs(surface.x+length*outgoing.x)>w ||
     Math.abs(surface.y+length*outgoing.y)>h)return Infinity
  return length
}

// Independently raycast the measured triangle meshes for reference points.
export function trace(g,objects,opt,pixel) {
  const light=ray(g,opt,pixel)
  const {surface,glass,outgoing}=light
  const caster=new T.Raycaster(surface,outgoing,1e-8,6-glass)
  const obj=caster.intersectObjects(objects,false)[0]
  const floor=tabletop(g,light)
  let length=-1,id=-1
  if(obj && obj.distance<floor) {
    length=obj.distance
    id=obj.object.userData.id
  } else if(glass+floor<6) {
    length=floor
    id=0
  }
  const target=surface.clone().addScaledVector(outgoing,length<0 ? 1.18 : length)
  return {...light,id,length,target,travel:length<0?-1:length+glass}
}

export function agreements(item) {
  const n=pixelCount, totals=[]
  for(const [index,f] of item.probe.entries()){
    const channels=[]
    for(const [j,brain] of item.brains.entries()){
      const scores=[0,0]
      for(let i=0;i<n;i++) {
        if(!effectAt(brain,f,i)) continue
        for(let a=0;a<4;a++)for(let b=a+1;b<4;b++) {
          const diff=at(brain,f,a,i)-at(brain,f,b,i)
          for(let body=0;body<2;body++) {
            const start=(index*2+body)*4*n+i
            scores[body]+=2*diff*(bit(item.responses,start+a*n)-bit(item.responses,start+b*n))
          }
        }
      }
      ensure(scores.every((x,k)=>x===item.signed2[index][j][k]),'Incorrect motor contrast')
      // At every mount, body zero appears at image right.
      channels.push((scores[0]-scores[1])/12)
    }
    totals.push(channels)
  }
  return totals
}

function learner(trial,brain) {
  const last=new Uint8Array(pixelCount*5)
  const memory=new Float64Array(last.length).fill(7/16)
  let checked=0,k=0
  for(let f=0; f<trial.frames.rows;f++) {
    if(brain.paid[k]?.[0]!==f)continue
    const [,lead]=brain.paid[k++]
    for(let i=0;i<pixelCount;i++){
      const p=lead*pixelCount+i, y=trial.frames[f*pixelCount+i]>=128
      const w=memory[p], v=w+(1.875*Number(y)-w)*.125
      const missing=!y && w>=35/64
      memory[p]=v-.125*v
      last[p]=Number(v>=35/64)
      ensure(bit(brain.missing,f*pixelCount+i)===Number(missing) &&
             at(brain,f,lead,i)===last[p],'Learning record mismatch')
      checked++
    }
  }
  ensure(k===brain.paid.length,'Unverified payment')
  validateSequence(trial,brain)
  return checked
}

export function verify(g,rec,arm,objects) {
  ensure(rec.pose.rows*g.stride===g.ticks && rec.frames.rows*g.exposure===g.ticks,
         'Truncated recording')
  const measured=opticalPaths(g,rec)
  let worst=0,angle=0,paths=0
  for(const item of rec.verify) {
    arm.set(rec,item.frame*g.exposure)
    for(const {spec,object} of arm.parts) {
      const matrix=object.matrixWorld.elements
      for(let k=0;k<3;k++){
        worst=Math.max(worst,Math.abs(matrix[12+k]-item.pos[spec.id][k]))
        for(let c=0;c<3;c++) worst=Math.max(worst,Math.abs(matrix[4*c+k]-item.basis[spec.id][3*k+c]))
      }
    }
    for(const check of item.rays) {
      const r=trace(g,objects,rec.optical,check.pixel)
      const path=measured(item.frame,check.pixel)
      ensure(path.id===check.hit && Math.abs(path.travel-check.travel)<2e-7,'Wrong range export')
      ensure(check.hit===r.id,'Ray hit '+r.id+' instead of '+check.hit+' at pixel '+check.pixel)
      angle=Math.max(angle,Math.abs(r.glass-check.glass),Math.abs(r.travel-check.travel))
      paths++
    }
  }
  ensure(worst<1e-11 && angle<1e-7,'The geometry differs from the physics record')
  const synapses=rec.brains.map(brain=>learner(rec,brain))
  checkAlternatives(rec)
  const points=agreements(rec)
  return {worst,angle,paths,synapses,points,measured,classified:rec.hit.length}
}

function opticalPaths(g,rec){
  const paths=Array.from({length:pixelCount},(_,i)=>ray(g,rec.optical,i))
  const background=paths.map(path=>tabletop(g,path))
  const offset=new Uint32Array(rec.frames.rows)
  const shape=new Uint8Array(256)
  for(const obj of g.shapes)shape[obj.id]=1
  ensure(rec.hit.length===rec.frames.length,'Missing first-surface records')
  let d=0
  for(let k=0;k<offset.length;k++) {
    offset[k]=d
    for(let i=0;i<pixelCount;i++) {
      const at=k*pixelCount+i,id=rec.hit[at]-1
      if(id<=0){
        ensure(id===(Number.isFinite(background[i])?0:-1),'Wrong table extent')
        ensure(id===0?rec.frames[at]<128:rec.frames[at]===20,'Wrong background value')
      }else {
        const range=rec.distance[d++]
        ensure(shape[id]===1 && paths[i].glass<range && range<background[i]+paths[i].glass,
          'Invalid optical depth')
      }
    }
  }
  ensure(d===rec.distance.length,'Incorrect depth count')
  // Use recorded first hits even at silhouette and tie boundaries.
  return (frame,pixel)=>{
    const light=paths[pixel],{surface,outgoing,glass}=light
    const start=frame*pixelCount
    const id=rec.hit[start+pixel]-1
    let length=id===0?background[pixel]:-1
    if(id>0){
      let at=offset[frame]
      for(let j=0;j<pixel;j++)at+=Number(rec.hit[start+j]>1)
      length=rec.distance[at]-glass
    }
    const target=surface.clone().addScaledVector(outgoing,length<0?1.16:length)
    return {...light,target,id,length,travel:length<0?-1:glass+length}
  }
}

// Rebuild the report times and every unmodified forecast between payments.
// The observer computes these after a life. Its state never reaches a PAULA cell.
function validateSequence(trial,brain) {
  const frames=trial.frames.rows, stride=pixelCount/8
  const payments=new Int8Array(frames).fill(-1)
  let j=0,previous=-1000
  for(const [t,stop,id] of brain.impulses){
    ensure(t>=10&&t-previous>=308&&stop>t&&stop<=frames*24&&id>=0&&id<=4,'Invalid onset')
    previous=t
    const k=7+Math.floor((t-10)/24)
    if(k>=frames)continue
    ensure(brain.paid[j]?.[0]===k&&brain.paid[j][1]===id,'Misplaced local payment')
    j++
    payments[k]=id
  }
  ensure(j===brain.paid.length,'Extra payment')
  ensure(brain.forecast.length===frames*5*stride&&brain.traces.length===frames*stride&&
    brain.missing.length===frames*stride&&brain.support.length===frames*4,'Missing neuron samples')
  const votes=new Uint16Array(4)
  const z=new Float64Array(pixelCount)
  const decay=511/512
  let active=0
  for(let k=0;k<frames;k++){
    for(let a=0;a<=4;a++){
      if(a===payments[k])continue
      const off=(k*5+a)*stride
      for(let i=off;i<off+stride;i++)ensure(brain.forecast[i]===(k?brain.forecast[i-5*stride]:0),
        'Changed an unselected forecast')
    }
    votes.fill(0)
    for(let i=0;i<pixelCount;i++) {
      const off=k*pixelCount+i
      const miss=bit(brain.missing,off)
      ensure(!miss||payments[k]>=0,'Omission without a payment')
      let v=z[i]
      if(v||miss){
        v=(decay*v+miss/512)*decay
        ensure(Number((1+1/1024-v)<=1)===bit(brain.traces,off),'Trace check')
        for(let dt=0;dt<22;dt++)v*=decay
        z[i]=v
      }else ensure(!bit(brain.traces,off),'Unpaid visual trace')
      const site=trial.case==='vertical'?(i+672)%pixelCount:
        trial.case==='horizontal'?i+(i%48<24?24:-24):i
      if(trial.frames[off]>=128||!bit(brain.traces,k*pixelCount+site)||at(brain,k,4,i))continue
      for(let a=0;a<4;a++)votes[a]+=at(brain,k,a,i)
    }
    for(let a=0;a<4;a++){
      ensure(votes[a]===brain.support[k*4+a],'Wrong visual support')
      if(votes[a]<2)continue
      ensure(brain.supported[active]?.[0]===k&&brain.supported[active][1]===a,'Wrong gain event')
      active++
    }
  }
  ensure(active===brain.supported.length,'Extra gain event')
}

function checkAlternatives(rec){
  const seen=new Set()
  for(const c of rec.choices){
    const {frame:k,brain:j,cut,before:a,after:b,results}=c
    ensure(k>=0&&k+7<rec.frames.rows&&rec.case==='cross'&&!seen.has(k*2+j),'Invalid intervention')
    seen.add(k*2+j)
    const id=x=>x<0?4:x
    ensure(a!==b&&id(cut[4])===a&&id(cut[6])===b&&cut[0]===k&&cut[1]===j&&cut[2]===c.body&&
      (rec.order[Math.floor(k/1000)]^j)===c.body&&c.real===(a<4),'Mismatched alternative')
    const brain=rec.brains[j]
    const event=brain.impulses.find(([t])=>t>=24*k+11&&t<=24*k+33)
    ensure((event?.[0]??-1)===cut[3]&&(event?.[2]??-1)===cut[4],'Changed factual command')
    const counts=new Uint16Array(5)
    ensure(results.length===pixelCount*5,'Missing alternative images')
    for(let i=0;i<pixelCount;i++){
      const p=k*pixelCount+i
      const keep=bit(brain.traces,p)&&rec.frames[p]<128&&!at(brain,k,4,i)
      ensure(Number(keep)===bit(c.lost,i),'Incorrect traced region')
      if(c.real)ensure(results[a*pixelCount+i]===rec.frames[p+7*pixelCount],'Factual image mismatch')
      if(keep)for(let m=0;m<5;m++)counts[m]+=Number(results[m*pixelCount+i]>=128)
    }
    ensure(counts.every((v,i)=>c.counts[i]===v),'Restoration mismatch')
  }
}
