import * as T from 'three'
import { skeleton, ensure } from './measure.js'

const radians = x => x*Math.PI/180
const clamp = (v,a,b) => Math.min(b,Math.max(a,v))

function solids(shapes) {
  const materials = {}
  for (const [kind, color, roughness, metalness] of [
    ['case', 0xf2f1e9, .52, .08], ['servo', 0x253036, .39, .25],
    ['bead', 0xff5114, .36, 0], ['stem', 0x273a40, .42, .65], ['post', 0x478a94, .36, .14],
  ]) materials[kind] = new T.MeshStandardMaterial({ color, roughness, metalness })

  materials.post.transparent = true
  materials.post.depthWrite = false
  materials.post.opacity = .26
  materials.post.side = T.DoubleSide
  const meshes = {}
  for (const s of shapes) {
    let geo
    const [a,b,c] = s.size
    switch (s.kind) {
      case 'case': case 'servo':
        geo = new T.BufferGeometry()
        geo.setAttribute('position', new T.BufferAttribute(s.vertices,3))
        geo.setIndex(new T.BufferAttribute(s.triangles,1))
        geo.computeVertexNormals()
        break
      case 'post': geo = new T.BoxGeometry(2*a, 2*b, 2*c); break
      case 'bead': geo = new T.SphereGeometry(a,32,18); break
      case 'stem': geo = new T.CapsuleGeometry(a, 2*b, 8, 16).rotateX(Math.PI/2); break
      case 'table': continue
      default: throw new Error('Unknown solid')
    }
    const mesh = new T.Mesh(geo, materials[s.kind])
    mesh.castShadow = mesh.receiveShadow = s.kind !== 'post'
    if (s.kind === 'post') {
      const perimeter = new T.EdgesGeometry(geo)
      mesh.add(new T.LineSegments(perimeter, new T.LineBasicMaterial({
        color:0x185e67, transparent:true, opacity:.58
      })))
    }
    meshes[s.name] = mesh
  }
  return meshes
}

// Observation scale, in metres. Separate from all geometry in the apparatus.
function worktop() {
  const c = document.createElement('canvas')
  c.height = c.width = 1536
  const g = c.getContext('2d')
  g.translate(768,768)
  const px = 768
  const shadow = g.createRadialGradient(0,33,28,0,33,110)
  shadow.addColorStop(0,'rgba(26,48,57,.55)')
  shadow.addColorStop(1,'rgba(26,48,57,0)')
  g.fillStyle = shadow
  g.fillRect(-170,-120,340,280)
  g.strokeStyle='rgba(55,85,88,.30)'
  g.lineWidth=1.5
  for (let i=1; i<=4; i++) {
    g.beginPath()
    g.arc(0,0,.1*i*px,0,2*Math.PI)
    g.stroke()
  }
  for (let i=0; i<72; i++) {
    g.rotate(Math.PI/36)
    g.beginPath()
    g.moveTo(0,px*.4)
    g.lineTo(0,px*(i%3===0 ? .423 : .410))
    g.stroke()
  }
  const tex = new T.CanvasTexture(c)
  tex.colorSpace = T.SRGBColorSpace
  tex.anisotropy = 4
  const overlay = new T.Mesh(new T.PlaneGeometry(2,2),
    new T.MeshBasicMaterial({map:tex, transparent:true, depthWrite:false}))
  overlay.position.z=.0001
  return overlay
}

function stage(model, trial, panels) {
  const rig = skeleton(model, trial)
  if (!panels) return rig
  const scene = new T.Scene()
  scene.background = new T.Color(0xe4ebe8)
  scene.fog = new T.Fog(0xe4ebe8, 1.62, 2.52)
  scene.add(rig.root)
  for (const { g, template } of rig.parts) {
    if (template.kind === 'table') {
      const floor = new T.Mesh(new T.PlaneGeometry(16,16),
        new T.MeshStandardMaterial({ color:0xc8d6d6, roughness:1 }))
      floor.receiveShadow = true
      floor.add(panels.top.clone())
      g.add(floor)
    } else g.add(panels.meshes[template.name].clone())
  }
  const hemi = new T.HemisphereLight(0xe8f6ff,0x879f9d,1.68)
  hemi.position.set(0,0,3)
  const sun = new T.DirectionalLight(0xfff6ea,2.15)
  sun.position.set(-.48,-.10,1.42)
  sun.target.position.set(0,-.18,.22)
  sun.castShadow = true
  sun.shadow.mapSize.set(1024,1024)
  Object.assign(sun.shadow.camera, { left:-.54, right:.54, bottom:-.54, top:.54, near:.04, far:2.3 })
  sun.shadow.normalBias=.00065
  sun.shadow.bias=-.00025
  sun.shadow.radius=6
  const rim = new T.DirectionalLight(0xe0f1ff,1.14)
  rim.position.set(.4,-1,.62)
  scene.add(hemi,sun,sun.target,rim)
  return { ...rig, scene, sun }
}

// Keep the same measured articulation when WebGL2 is unavailable. Draw only
// the joint centres, links, fixtures and bead and label this view explicitly.
function lines(ctx, rig, camera, left, width, height) {
  const v = new T.Vector3()
  const xy = (g, dz=0) => {
    g.localToWorld(v.set(0,0,dz))
    v.project(camera)
    return [(v.x+1)*width/2,(1-v.y)*height/2]
  }
  ctx.save()
  ctx.translate(left,0)
  ctx.beginPath(); ctx.rect(0,0,width,height); ctx.clip()
  rig.root.updateMatrixWorld()
  ctx.fillStyle='#e2ebe9'
  ctx.fillRect(0,0,width,height)
  ctx.lineCap='round'
  for (const { template, g } of rig.parts) if (template.kind==='post') {
    ctx.beginPath(); ctx.moveTo(...xy(g,-template.size[2])); ctx.lineTo(...xy(g,template.size[2]))
    ctx.strokeStyle='#49848d'; ctx.lineWidth=12; ctx.stroke()
  }
  for (const id of [2,3,4,5,6,7,8]) {
    const g = rig.links[id]
    ctx.beginPath(); ctx.moveTo(...xy(g.parent)); ctx.lineTo(...xy(g))
    ctx.strokeStyle='#27454a'; ctx.lineWidth=id===8?3:10; ctx.stroke()
  }
  for (const [i,g] of rig.links.entries()) if (i) {
    ctx.fillStyle=i===8?'#db4811':'#fdfdfb'
    ctx.beginPath(); ctx.arc(...xy(g),i===8?6:7,0,2*Math.PI); ctx.fill()
    ctx.strokeStyle='#27454a'; ctx.lineWidth=2; ctx.stroke()
  }
  ctx.restore()
}

export function studio(parent, model, paint) {
  const canvas = document.createElement('canvas')
  canvas.setAttribute('aria-hidden','true')
  canvas.className = 'surface'
  const context = canvas.getContext('webgl2', { antialias:true, alpha:false })
  const gl = context && new T.WebGLRenderer({canvas,context,antialias:true,alpha:false})
  const ctx = gl ? null : canvas.getContext('2d')
  ensure(gl || ctx, 'A browser with Canvas is required')
  const panels = gl && { meshes:solids(model.shapes), top:worktop() }
  parent.prepend(canvas)
  if (gl) {
    gl.shadowMap.enabled=true
    gl.shadowMap.type=T.PCFShadowMap
    gl.setScissorTest(true)
  }
  const camera = new T.OrthographicCamera(-1,1,1,-1,.01,4)
  camera.up.set(0,0,1)
  const look = new T.Vector3()
  const pointers = new Map()
  let az, el, zoom, mode, rigs=[], current=null, distance=null

  function preset(view) {
    mode=view
    az = mode==='overhead' ? -20 : mode==='front' ? -2 : mode==='jaw' ? -32 : -55
    el = mode==='overhead' ? 89.95 : mode==='jaw' ? 16 : mode==='front' ? 30 : 15
    zoom=1
    paint()
  }

  function orient(dx=0,dy=0,factor=1) {
    az += dx
    el=clamp(el+dy,7,89.95)
    zoom=clamp(zoom*factor,.7,2.65)
    paint()
  }
  function draw(trial, frames) {
    if (trial!==current) {
      for (const r of rigs) r.sun?.shadow.dispose()
      rigs=[0,1].map(()=>stage(model,trial,panels))
      current=trial
    }
    const w = parent.clientWidth, h = parent.clientHeight
    if (!w || !h) return
    const aspect = w/(2*h)
    const scale = Math.min(Math.max(1.25,devicePixelRatio||1), 2)
    const sw=2*Math.round(w*scale/2), sh=Math.round(h*scale)
    if (canvas.width!==sw || canvas.height!==sh) {
      if (gl) gl.setSize(sw,sh,false)
      else {
        canvas.width=sw
        canvas.height=sh
        ctx.setTransform(sw/w,0,0,sh/h,0,0)
      }
    }

    const close = mode==='jaw'
    const high = mode==='overhead'
    const span = Math.max(close ? .285 : high ? .68 : .596, (close ? .33 : high ? .49 : .57)/aspect)/zoom
    const pitch = radians(el), yaw = radians(az)
    look.set(0, close ? -.348 : high ? -.19 : -.208, close ? .38 : high ? .199 : aspect < 1 ? .19 : .228)
    const r = 1.55*Math.cos(pitch)
    camera.position.set(r*Math.sin(yaw),-r*Math.cos(yaw),1.55*Math.sin(pitch)).add(look)
    camera.lookAt(look)
    Object.assign(camera,{ left:-span*aspect/2,right:span*aspect/2,top:span/2,bottom:-span/2 })
    camera.updateProjectionMatrix()
    camera.updateMatrixWorld()
    for (let i=0;i<2;i++) {
      rigs[i].pose(frames[i].seq,frames[i].i)
      if (gl) {
        gl.setViewport(i*sw/2,0,sw/2,sh)
        gl.setScissor(i*sw/2,0,sw/2,sh)
        gl.render(rigs[i].scene,camera)
      } else lines(ctx,rigs[i],camera,i*w/2,w/2,h)
    }
  }
  function pointer(e) { return {x:e.clientX,y:e.clientY} }
  function gap() {
    const [a,b]=pointers.values()
    return Math.max(1,Math.hypot(a.x-b.x,a.y-b.y))
  }
  canvas.onpointerdown=e=>{
    if (e.button!==0 || pointers.size>=2) return
    canvas.setPointerCapture(e.pointerId)
    pointers.set(e.pointerId,pointer(e))
    if (pointers.size===2) distance=gap()
  }
  canvas.onpointermove=e=>{
    const prev = pointers.get(e.pointerId)
    if (!prev) return
    pointers.set(e.pointerId,pointer(e))
    if (pointers.size===2) {
      const d=gap()
      orient(0,0,d/distance)
      distance=d
    } else orient((prev.x-e.clientX)*.34,(e.clientY-prev.y)*.27)
  }
  canvas.onlostpointercapture=canvas.onpointercancel=canvas.onpointerup=e=>pointers.delete(e.pointerId)
  canvas.onwheel=e=>{
    if (e.ctrlKey) {
      e.preventDefault()
      orient(0,0,Math.exp(-e.deltaY*.018))
    }
  }
  return { draw, preset, orient, schematic:!gl }
}
