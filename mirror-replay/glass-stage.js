// Reconstruct the observer's view from the two measured kinematic trees.
// The shared camera is a separate, immutable array of recorded intensities.
import * as T from 'three'
import { Reflector } from 'three/addons/objects/Reflector.js'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { armature, attach, shellBuffers, verify } from './glass-data.js'

const vector=(...args)=>new T.Vector3(...args)
const up=vector(0,0,1)
const matte=(color,opts={})=>new T.MeshStandardMaterial({color,roughness:.68,...opts})
const plain=(color,opts={})=>new T.MeshBasicMaterial({color,...opts})
function solid(parent,geometry,material,x=0,y=0,z=0){
  const piece=new T.Mesh(geometry,material)
  piece.position.set(x,y,z)
  parent.add(piece)
  return piece
}

function disc(parent,r,mat,x,y,z){
  return solid(parent,new T.CircleGeometry(r,64),mat,x,y,z)
}

function floor(scene,g) {
  const floor=solid(scene,new T.PlaneGeometry(2*g.tabletop[0],2*g.tabletop[1]),matte(0xc5d2d1),0,0,g.floor)
  floor.receiveShadow=true
  const grid = new T.GridHelper(2,20,0x566d67,0x70827e)
  grid.material.transparent=true
  grid.material.opacity=.145
  grid.material.depthWrite=false
  grid.rotation.x=Math.PI/2
  grid.position.z=g.floor+.0002
  scene.add(grid)
  const c=document.createElement('canvas')
  c.width=c.height=256
  const ctx=c.getContext('2d'), grad=ctx.createRadialGradient(128,128,20,128,128,128)
  grad.addColorStop(0,'#263136ab')
  grad.addColorStop(.24,'#2631366b')
  grad.addColorStop(.6,'#26313622')
  grad.addColorStop(1,'#26313600')
  ctx.fillStyle=grad
  ctx.fillRect(0,0,256,256)
  const spot=plain(0xffffff,{map:new T.CanvasTexture(c),transparent:true,depthWrite:false})
  for(const side of [-1,1]){
    disc(scene,.122,spot,side*.23,0,g.floor+.0005)
    const ring=plain(0x5e7978,{transparent:true,opacity:.65,depthWrite:false})
    for(let j=0;j<4;j++){
      const rim=new T.RingGeometry(.106,.1075,24,1,(j+.05)*Math.PI/2,.9*Math.PI/2)
      solid(scene,rim,ring,side*.23,0,g.floor+.00055)
    }
  }
}

function lights(scene) {
  scene.add(new T.HemisphereLight(0xfaffff,0xe3dbd0,1.23))
  const key=new T.DirectionalLight(0xfff9ed,2.05)
  key.position.set(1.9,-1.7,3.45)
  key.castShadow=true
  Object.assign(key.shadow.camera,{top:.98,bottom:-.98,right:.98,left:-.98,near:2,far:6})
  key.shadow.normalBias=.0009
  key.shadow.bias=-.00012
  key.shadow.radius=3
  key.shadow.mapSize.set(1536,1536)
  const fill=new T.DirectionalLight(0xf0faff,1.15)
  fill.position.set(-1,2,.8)
  scene.add(key,fill)
}

function mirror(scene,g,annotations) {
  const [w,h]=g.extent
  const frame=new T.Group()
  frame.position.fromArray(g.center)
  const panel=new Reflector(new T.PlaneGeometry(2*w,2*h),
        {color:0xa6c4ce,textureWidth:1536,textureHeight:1024,clipBias:.0001,multisample:0})
  // An 8-bit texture keeps playback available on devices without floating point targets.
  panel.getRenderTarget().texture.type=T.UnsignedByteType
  const bounce=panel.onBeforeRender
  panel.onBeforeRender=function(...args) {
    const visibility=annotations.visible
    annotations.visible=false
    try { bounce.apply(this,args) } finally { annotations.visible=visibility }
  }
  frame.add(panel)
  const steel=matte(0x32484c,{metalness:.23,roughness:.4})
  const nickel=matte(0x9eadaa,{metalness:.28,roughness:.38})
  solid(frame,new T.BoxGeometry(2*w+.014,2*h+.014,.004),steel,0,0,-.0021)
  for(const i of [-1,1]){
    solid(frame,new T.BoxGeometry(.007,2*h+.014,.012),steel,i*(w+.0035),0,-.001)
    solid(frame,new T.BoxGeometry(2*w,.007,.012),steel,0,i*(h+.0035),-.001)
    solid(frame,new T.BoxGeometry(.002,2*h,.002),nickel,i*(w+.001),0,.004)
    solid(frame,new T.BoxGeometry(2*w,.002,.002),nickel,0,i*(h+.001),.004)
    solid(frame,new T.BoxGeometry(.074,.012,.068),steel,i*(w-.056),-h-.009,0)
  }
  scene.add(frame)
  return opt=>{
    const n=vector(...opt.face)
    frame.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(up.clone().cross(n),up,n))
    frame.updateMatrixWorld()
  }
}

function pinhole(layer){
  const holder=new T.Group(), housing=new T.Group()
  holder.add(housing)
  const steel=matte(0x243337,{metalness:.14})
  const silver=matte(0x678183,{metalness:.2})
  // The pinhole is a point in the physical model. This bracket is an observer annotation.
  solid(housing,new T.BoxGeometry(.063,.045,.025),steel,0,0,-.031)
  for(const [r,z,material] of [[.018,-.013,silver],[.015,-.005,steel]]){
    const hood=solid(housing,new T.CylinderGeometry(r,r,.012,48),material,0,0,z)
    hood.rotation.x=Math.PI/2
  }
  disc(housing,.0115,plain(0x101c22),0,0,.0013)
  disc(housing,.004,plain(0x5bd2bf),0,0,.0015)
  disc(housing,.0021,plain(0xc4dfd2),.024,.013,-.018)
  // Back face seen from the room. Status light is a static drawing.
  solid(housing,new T.BoxGeometry(.049,.031,.001),silver,0,0,-.044)
  solid(housing,new T.BoxGeometry(.047,.029,.001),steel,0,0,-.045)
  solid(housing,new T.BoxGeometry(.009,.002,.001),plain(0x7de6ba),-.014,.009,-.046)
  for(let i=0;i<6;i++)solid(housing,new T.BoxGeometry(.0013,.008,.001),
    plain(0x0b171c),.005+.0028*i,-.006,-.046)
  const post=solid(holder,new T.CylinderGeometry(.0035,.004,1,20),silver)
  post.rotation.x=Math.PI/2
  const base=solid(holder,new T.CylinderGeometry(.04,.046,.008,48),steel)
  base.rotation.x=Math.PI/2
  layer.add(holder)
  return (opt,z)=>{
    holder.position.fromArray(opt.eye)
    const axis=vector(...opt.axes[0])
    housing.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(
      vector(...opt.axes[1]).negate(),vector(...opt.axes[2]),axis))
    const h=holder.position.z-z
    post.position.copy(axis).multiplyScalar(-.031)
    post.position.z=-h*.5
    post.scale.y=h
    base.position.copy(post.position)
    base.position.z=-h+.004
  }
}

function beam(parent){
  const layer=new T.Group()
  parent.add(layer)
  const red=plain(0xc73811), sun=plain(0xffeb91)
  const beam=()=>solid(layer,new T.CylinderGeometry(.0024,.0024,1,12),red)
  const a=beam(),b=beam()
  const endpoint=()=>solid(layer,new T.SphereGeometry(.008,18,12),red)
  const turn=endpoint(),hit=endpoint()
  solid(turn,new T.SphereGeometry(.006,12,8),sun,0,.005,.003)
  const axis=vector(0,1,0)
  function leg(edge,from,to){
    edge.position.lerpVectors(from,to,.5)
    edge.scale.y=from.distanceTo(to)
    edge.quaternion.setFromUnitVectors(axis,to.clone().sub(from).normalize())
  }
  return light=>{
    layer.visible=!!light
    if(!light) return
    const {eye,surface,target,id}=light
    leg(a,eye,surface)
    leg(b,surface,target)
    turn.position.copy(surface)
    hit.visible=id>=0
    hit.position.copy(target)
  }
}

const shots={
  room:[[0,1.15,.425],[0,-.258,.136],29],
  optical:[[.005,.74,1.36],[0,-.32,.107],39],
  above:[[0,.009,1.84],[0,-.26,0],33],
}

function studio(canvas,g,model,notify) {
  const gl=canvas.getContext('webgl2',{antialias:true,alpha:false,preserveDrawingBuffer:false})
  if(!gl)return null
  canvas.addEventListener('webglcontextrestored',notify)
  const renderer=new T.WebGLRenderer({canvas,context:gl,antialias:true,alpha:false})
  renderer.shadowMap.enabled=true
  renderer.shadowMap.type=T.PCFShadowMap
  const scene=new T.Scene(), annotations=new T.Group()
  scene.background=new T.Color(0xdce6e6)
  scene.fog=new T.FogExp2(0xe0e6e4,.117)
  scene.add(model.root,annotations)
  const eye=new T.PerspectiveCamera(30,1,.014,13)
  eye.up.copy(up)
  const orbit=new OrbitControls(eye,canvas)
  orbit.enablePan=false
  orbit.minPolarAngle=.001
  orbit.maxPolarAngle=Math.PI*.488
  orbit.minAzimuthAngle=Math.PI-1.32
  orbit.maxAzimuthAngle=Math.PI+1.32
  orbit.minDistance=.55
  orbit.maxDistance=2.45
  orbit.rotateSpeed=.67
  orbit.zoomSpeed=.72
  orbit.addEventListener('change',notify)
  floor(scene,g)
  lights(scene)
  const tilt=mirror(scene,g,annotations), mount=pinhole(annotations), line=beam(annotations)
  let fov=30,scale=0
  function size(pixelRatio=Math.min(window.devicePixelRatio||1,2)){
    const w=canvas.clientWidth, h=canvas.clientHeight
    if(!w || !h)return
    const ratio=Math.min(pixelRatio,2600/w,1850/h)
    if(scale!==ratio || canvas.width!==Math.floor(w*ratio)||canvas.height!==Math.floor(h*ratio)){
      renderer.setPixelRatio(ratio)
      scale=ratio
      renderer.setSize(w,h,false)
    }
    eye.aspect=w/h
    eye.fov=2*Math.atan(Math.tan(fov*Math.PI/360)*Math.max(1,1.51/eye.aspect))*180/Math.PI
    eye.updateProjectionMatrix()
  }
  function camera(from,to,angle){
    fov=angle
    eye.position.fromArray(from)
    orbit.target.fromArray(to)
    eye.lookAt(orbit.target)
    orbit.update()
    size()
  }
  function project(x,y,z){
    const v=vector(x,y,z).project(eye)
    return [(v.x+1)*50,(1-v.y)*50]
  }
  return {
    scene,renderer,eye,orbit,camera,project,size,
    set:opt=>{tilt(opt);mount(opt,g.floor)},
    view:name=>camera(...shots[name]),
    draw:light=>{line(light);renderer.render(scene,eye)},
  }
}

export function stage(canvas,g,notify){
  const model=armature(g)
  const meshes=attach(model,shellBuffers(g),[
    matte(0xfaf6ed,{side:T.DoubleSide}),
    matte(0x233035,{side:T.DoubleSide,roughness:.52}),
  ])
  const picture=studio(canvas,g,model,notify)
  let rec, measured
  return {
    picture,model,meshes,
    select(data){
      rec=data
      const checked=verify(g,data,model,meshes)
      measured=checked.measured
      picture?.set(rec.optical)
      return checked
    },
    render(tick,pixel,paint=true){
      const time=pixel===null?tick:Math.floor(tick/g.exposure)*g.exposure
      model.set(rec,time)
      const path=pixel===null?null:measured(time/g.exposure,pixel)
      if(picture&&paint)picture.draw(path)
      return path
    },
  }
}
