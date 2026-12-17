import './glass.css'
import { stage } from './glass-stage.js'
import { at, bit, effectAt, ensure, load, pixelCount, row } from './glass-data.js'
import { chart, compare, study } from './glass-inspect.js'

const $=id=>document.getElementById(id)
const all=sel=>[...document.querySelectorAll(sel)]
const label=(id,value)=>{if($(id).textContent!==value) $(id).textContent=value}
const main=document.querySelector('main')
const dialog=document.querySelector('dialog')
const head={
  info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v6M12 7v.4',
  reset:'M3 11a9 9 0 1 1 1 6M3 4v7h7',
  expand:'M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6',
  forward:'M4 12h16M13 5l7 7-7 7',
  play:'M6 3v18l14-9Z',pause:'M6 4h4v16H6ZM14 4h4v16h-4Z',
  prev:'M5 5v14m14-14L9 12l10 7Z',next:'M19 5v14M5 5l10 7-10 7Z',
  close:'M5 5l14 14M5 19 19 5',
}
function icon(node,key){
  node.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+head[key]+
    '" fill="'+(['play','pause'].includes(key)?'currentColor':'none')+
    '" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>'
}
all('i').forEach(el=>icon(el,el.dataset.icon))
const arrow='<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14"><path d="m3 5 4 4 4-4" fill="none" stroke="#163532" stroke-width="1.5"/></svg>'
document.documentElement.style.setProperty('--arrow','url("data:image/svg+xml,'+encodeURIComponent(arrow)+'")')

function time(t,detail=false) {
  const ms=t*4, s=Math.floor(ms/1000)
  return Math.floor(s/60)+':'+String(s%60).padStart(2,'0')+(detail?'.'+String(ms%1000).padStart(3,'0'):'')
}
const letter=j=>j?'B':'A', side=b=>b?'Left':'Right'
const metal=[[45,232,192],[255,125,74]]
const types={cross:'Cable switch',stay:'Fixed cables',open:'Feedback cut',
             synchronous:'In sync',still:'Silent',reverse:'Reversed',vertical:'Vertical shift',
             horizontal:'Horizontal shift',diffuse:'Shared signal'}
const modeTitle={
  cross:'Both arms are powered. Two brains see the same mirror. At 96 seconds, their motor cables switch.',
  stay:'Both arms are powered. Each brain keeps the same arm for the whole recording.',
  open:'The cables switch. Visual predictions still form, but their influence on movement is disconnected from birth.',
  synchronous:'The cables switch between two identical brains. The common image makes it impossible to tell them apart.',
  still:'The cables switch with spontaneous drive disconnected. Look for any motor output.',
  reverse:'The visual signal reaches the opposing movement. The cables still switch.',
  diffuse:'The visual signal is divided among all four movements.',
  vertical:'The local traces arrive half an image away in the vertical direction.',
  horizontal:'The local traces arrive half an image away in the horizontal direction.',
}
const keyText = key => {
  const [a,b]=key.split('-')
  return (a==='pilot'?'Pilot':'Pair '+a)+' · '+types[b]
}
const limit=(x,a,b)=>Math.min(b,Math.max(a,x))
const assign=(rec,j,t)=>rec.order[Math.floor(t/24000)]^j
const active=(brain,t)=>brain.impulses.find(([start,end])=>start<=t&&t<end)?.[2]??-1
function motor(rec,i){
  if(i<0)return 'Quiet'
  if(i===4)return 'Pause'
  const coil=rec.cable[i>>1]
  return (Math.abs(coil)===1?'Pan':'Pitch')+((i%2?1:-1)*coil>0?' +':' −')
}
const e=(name,attrs)=>Object.assign(document.createElement(name),attrs)

function camera(canvas,intensity,overlay=null) {
  const ctx=canvas.getContext('2d',{alpha:false})
  const image=ctx.createImageData(48,28),buf=image.data
  for(let i=0;i<pixelCount;i++){
    const color=overlay?.(i)
    const x=color?0:intensity[i]
    buf[4*i]=color?color[0]:x
    buf[4*i+1]=color?color[1]:x
    buf[4*i+2]=color?color[2]:x
    buf[4*i+3]=255
  }
  ctx.putImageData(image,0,0)
}
const legends={
  vary:'Color marks pixels predicted to differ between movements.',
  lost:'Color marks predicted light missing in the last comparison.',
  trace:'Color marks the most recent firing of short-lived discrepancy traces.',
}
function predictions(rec,t,kind){
  const f=Math.floor((t-(kind==='lost'?4:kind==='trace'?6:5))/24)
  for(const [j,brain] of rec.brains.entries()){
    const background=row(rec.frames,Math.floor(t/24)).map(x=>x*.38+9)
    const light=i=>kind==='vary'?effectAt(brain,f,i):kind==='lost'?
      bit(brain.missing,f*pixelCount+i):kind==='trace'?
      bit(brain.traces,f*pixelCount+i):at(brain,f,+kind,i)
    camera($('map'+j),background,i=>f>=0&&light(i)?metal[j]:null)
  }
  label('legend',legends[kind]||'Color marks pixels predicted to be bright after the selected output.')
}

function fail(error){
  main.hidden=true
  $('boot').hidden=false
  label('boot','Unable to verify the replay. '+error.message)
  console.error(error)
}
async function start() {
  const master=await load('manifest'),g=master.geometry
  let rec,checks,t=22805,view='room',pixel=null,running=false,scheduled=false
  let shown=-1,read=-1,lastPrediction=-2,overlay=-1,dirty=true,graph,loading=false,stamp
  let test=null,score=0,attempted=0,queue=[]
  const input=$('clock')
  const maximum=()=>test?23999:71999
  const canInspect=location.hash==='#inspect'
  const station=stage($('world'),g,refresh),desk=station.picture
  const track=document.querySelector('#play i')
  const views=all('[data-view]')
  const jumps=all('[data-tick]')
  for(const key of master.files)$('trial').add(new Option(keyText(key),key))
  if(!desk){
    view='camera'
    $('views').hidden=true
    $('reset').hidden=true
  }

  function reset(){
    if(view!=='camera')desk?.view(view)
    dirty=true
    refresh()
  }
  function mode(newView) {
    view=desk?newView:'camera'
    if(view==='optical' && pixel===null){
      const values=row(rec.frames,Math.floor(t/24))
      const hit=values.findIndex((x,i)=>x>127&&i%48<24&&i>=48*7)
      pixel=hit>=0?hit:values.findIndex(x=>x>=128)
      if(pixel<0)pixel=24+48*14
    }
    $('scene').classList.toggle('path',view!=='room')
    $('zoom').hidden=view!=='camera'
    $('world').hidden=view==='camera'
    $('reset').hidden=view==='camera'
    $('caption').style.color=view==='camera'?'#d5e4dc':''
    views.forEach(button=>button.setAttribute('aria-pressed',button.dataset.view===view))
    shown=read=overlay=-1
    reset()
  }

  function point(id,xyz,offset,enable=true){
    const el=$(id)
    el.hidden=!enable||view==='camera'||!desk
    if(el.hidden)return
    const [x,y]=desk.project(...xyz)
    if(x<7||x>93||y<4||y>94) {el.hidden=true;return}
    el.style.left=x+'%'
    el.style.top='calc('+y+'% + '+offset+'px)'
  }
  function labels(){
    const top=g.center[2]+g.extent[1]
    point('mirror-label',[0,g.center[1],top],-14,view==='room')
    point('eye-label',rec.optical.eye,-26,view==='room')
    for(let b=0;b<2;b++){
      const id=side(b).toLowerCase(),j=assign(rec,b,t)
      point(id,[b?.23:-.23,.059,g.floor],9,view==='room')
      label(id,test?side(b):($('scene').clientWidth<500?'':'Brain ')+letter(j)+' · '+side(b))
      $(id).className='station'+(test?'':j?' b':' a')
    }
  }

  function updatePath(light) {
    const frame=Math.floor(t/24)
    const selected=pixel!==null&&view!=='room'
    $('target').hidden=!selected
    if(selected){
      const x=pixel%48,y=Math.floor(pixel/48)
      $('target').style.left=(x/48*100)+'%'
      $('target').style.top=(y/28*100)+'%'
      const value=rec.frames[frame*pixelCount+pixel]
      label('pixel','Pixel '+(x+1)+', '+(y+1)+'  ·  '+value+'/255  ·  '+(value>=128?'Spikes':'Silent'))
    }else label('pixel',desk?'Select a pixel to trace its reflection.':'Select a pixel to inspect its input.')
    if(view==='optical'){
      const shape=g.shapes.find(q=>q.id===light.id)
      const body=shape&&g.bodies[shape.body].name.split('_')[0]
      const kind=light.id===-1?'No return':light.id===0?'Table':(body==='arm0'?'Right arm':'Left arm')
      label('caption','Camera → mirror → '+kind.toLowerCase()+(light.id<0?'':'  ·  '+light.travel.toFixed(3)+' m'))
    }else if(view==='camera'){
      label('caption','Recorded light  ·  Frame '+(frame+1))
    }else{
      const action=rec.case==='stay'?'Fixed cables':t>=48000?'Cables restored':t>=24000?'Cables crossed':'Initial wiring'
      label('caption',test?'Observe both arms':action+'  ·  Drag to rotate')
    }
  }

  const cells=[0,1].map(j=>{
    const tr=e('tr',{className:j?'b':'a'})
    tr.append(e('th',{scope:'row',textContent:letter(j)}))
    $('predicted').append(tr)
    return [0,1,2,3,4].map(i=>{
      const button=e('button',{onclick:()=>{
        $('mode').value=String(i)
        show(true)
        $('maps').scrollIntoView({block:'nearest'})
      }})
      const td=e('td')
      td.append(button)
      tr.append(td)
      return button
    })
  })
  $('unpick').onclick=()=>{pixel=null;mode(view==='optical'?'room':view)}
  function microscope(frame){
    $('inspect').hidden=pixel===null||view==='room'||!!test
    if($('inspect').hidden)return
    const x=pixel%48,y=Math.floor(pixel/48)
    const f=Math.floor((t-5)/24)
    const value=rec.frames[frame*pixelCount+pixel]
    label('coordinate','Pixel '+(x+1)+', '+(y+1))
    label('exposure','Frame delivered at '+time(frame*24,true)+'. Light level '+value+' of 255.')
    label('location',value>=128?'Both receptors fire. The threshold is 128.':'Both receptors are silent. The threshold is 128.')
    label('when',f<0?'No forecast yet':'Last forecast at '+time(24*f+5,true))
    for(let j=0;j<2;j++)for(let i=0;i<5;i++){
      const button=cells[j][i]
      const light=at(rec.brains[j],f,i,pixel)
      button.classList.toggle('on',!!light)
      button.textContent=f<0?'–':light?'Bright':'Dark'
      button.title=motor(rec,i)+' · Show all pixels'
    }
  }

  function show(force=false) {
    if(!rec||loading)return
    const frame=Math.floor(t/g.exposure), step=view==='room'?Math.floor(t/g.stride):frame
    const phase=Math.floor(t/24000)
    if(force||dirty||read!==frame||Math.floor((t-5)/24)!==lastPrediction)microscope(frame)
    lastPrediction=Math.floor((t-5)/24)
    const page=$('mode').value
    const q=Math.floor((t-(page==='lost'?4:page==='trace'?6:5))/24)
    if(force||dirty||shown!==step){
      const path=station.render(t,view==='optical'?pixel:null,view!=='camera')
      updatePath(path)
      labels()
      dirty=false
      shown=step
    }
    if(force||read!==frame){
      const light=row(rec.frames,frame)
      camera($('raw'),light)
      if(view==='camera')camera($('large'),light)
    }
    if(test){
      const ch=active(rec.brains[test.brain],t)
      all('#pulses span').forEach((s,k)=>s.classList.toggle('on',k===ch))
      label('state',ch===4?'Paused':ch<0?'Quiet':'Lead '+(ch+1)+'  ·  '+motor(rec,ch))
    }else{
      if(force||read!==frame||overlay!==q)predictions(rec,t,page)
      for(let j=0;j<2;j++){
        const channel=active(rec.brains[j],t)
        label('arm'+j,side(assign(rec,j,t))+' arm')
        label('motor'+j,(channel<0||channel===4?'':'L'+(channel+1)+' · ')+motor(rec,channel))
      }
      if(force||read!==frame)graph(t)
    }
    overlay=q
    read=frame
    input.value=t
    input.style.setProperty('--at',100*t/maximum()+'%')
    input.setAttribute('aria-valuetext',time(t,true))
    label('now',time(t,true))
    for(let j=0;j<3;j++)jumps[j].setAttribute('aria-current',String(j===phase))
  }

  function frame(now){
    scheduled=false
    if(running){
      const d=(now-stamp)*.25*parseFloat($('speed').value)
      const add=Math.floor(d)
      if(add>0){
        stamp+=(now-stamp)*(add/d)
        t=Math.min(t+add,maximum())
        if(t===maximum())play(false)
      }
    }
    show()
    if(running)schedule()
  }
  function refresh(){
    dirty=true
    schedule()
  }
  function schedule(){
    if(!scheduled){
      scheduled=true
      requestAnimationFrame(frame)
    }
  }
  function play(toggle){
    running=toggle
    if(running&&t>=maximum())t=0
    icon(track,running?'pause':'play')
    $('play').setAttribute('aria-label',running?'Pause':'Play')
    stamp=performance.now()
    schedule()
  }
  function seek(to,keep=false){
    if(!keep)play(false)
    t=limit(Math.round(to),0,maximum())
    show(true)
  }
  function step(delta){
    seek((Math.floor(t/24)+delta)*24)
  }
  function report(key) {
    const {proof,brains}=rec,f=brains[0]
    const details=$('receipt')
    details.replaceChildren(e('h3',{textContent:'Recording'}))
    const items=[
      keyText(key)+' · '+(master.pilot?'Excluded from the study':'Study A7a'),
      'Enrolled pair '+rec.enrolled.join(', ')+'. Applied phase seeds '+rec.seed.join(', ')+'. Cable map ('+rec.cable.join(', ')+').',
      f.cells.toLocaleString('en-US')+' cells and '+f.synapses.toLocaleString('en-US')+' contacts per brain.',
      'Checked consistency of '+checks.classified.toLocaleString('en-US')+' stored first-surface labels and independently traced '+checks.paths+' reference rays. Reconstructed '+checks.synapses.reduce((a,b)=>a+b,0).toLocaleString('en-US')+' local updates. Ranges use the recorded geometry. No sensor values come from this page.',
    ]
    for(const str of items)details.append(e('p',{textContent:str}))
    details.append(e('pre',{textContent:['Physical and neural arrays',proof.body,'Evidence',proof.electrical,'Viewer payload',$('evidence-'+key).dataset.sha].join('\n')}))
  }
  async function open(key,atTick=22805) {
    if(loading)return
    play(false)
    loading=true
    $('trial').disabled=$('blind').disabled=true
    main.inert=true
    label('note','Verifying recording…')
    try {
      const data=await load(key)
      const tested=station.select(data)
      ensure(data.frames.rows===3000&&data.brains.length===2,'Wrong number of observations')
      rec=data
      checks=tested
      $('trial').value=key
      graph=chart(rec,checks.points,seek,time)
      compare(rec,seek,motor,camera,time)
      report(key)
      t=atTick
      dirty=true
      pixel=null
      mode(test?'camera':view)
      label('explain',test?'Both arms move. Watch one brain’s output and the shared image during the first 96 seconds.':modeTitle[rec.case])
      label('question',test?'Which arm is it driving?':'Two arms in a mirror')
      label('note',test?'Left and right refer to the two sides of the recorded image.':(master.pilot?'Excluded pilot. Each command has a moving average for every pixel. ':'')+
        (!desk?'WebGL is unavailable. Showing the exact camera frames.':'You see the 3D room. Each brain receives only the grayscale image and one startup pulse.'))
      label('custody',test?'Blind round':keyText(key)+' · '+(master.pilot?'Excluded recording':'A7a')+' · 3,000 exposures')
      label('until',test?'/ 1:36':'/ 4:48')
      for(let j=0;j<3;j++){
        jumps[j].hidden=!!test
        labelJump(j,rec.case==='stay'?['Start','1:36','3:12'][j]:['Start','Switch','Return'][j])
      }
      input.max=maximum()
      $('jumps').hidden=!!test
      $('maps').hidden=$('record').hidden=$('trial').hidden=!!test
      $('challenge').hidden=!test
      label('blind',test?'Exit round':'Try it blind')
      $('boot').hidden=true
      main.hidden=false
      main.inert=false
      $('trial').disabled=$('blind').disabled=false
      loading=false
      desk?.size()
      if(view!=='camera')desk.view(view)
      show(true)
      main.dataset.ready='yes'
    }catch(err){fail(err)}
  }
  function labelJump(j,str){jumps[j].textContent=str}
  function newRound(){
    if(loading)return
    const random=()=>crypto.getRandomValues(new Uint32Array(1))[0]/4294967296
    if(!queue.length)queue=master.files.filter(k=>k.endsWith('-cross'))
    const [key]=queue.splice(Math.floor(random()*queue.length),1)
    test={brain:random()>.5?1:0,done:false}
    $('another').hidden=true
    $('answerLeft').disabled=$('answerRight').disabled=false
    label('outcome','Tap a side when you’re ready.')
    const d=$('pulses')
    d.replaceChildren()
    for(let i=0;i<4;i++)d.append(e('span',{textContent:'L'+(i+1)}))
    d.append(e('strong',{id:'state'}))
    open(key,0).then(()=>{if(!loading)play(true)})
  }
  function answer(b){
    if(!test||test.done||loading)return
    play(false)
    test.done=true
    attempted++
    const control=assign(rec,test.brain,t)
    if(b===control)score++
    label('outcome',(b===control?'Correct. ':'It was the other arm. ')+'Brain '+letter(test.brain)+' powered the '+side(control).toLowerCase()+' arm. '+score+' of '+attempted+' correct.')
    $('answerLeft').disabled=$('answerRight').disabled=true
    $('another').hidden=false
    label('blind','Explore pair')
    label('another',queue.length?'Next pair':'Play again')
  }
  $('answerLeft').onclick=()=>answer(1)
  $('answerRight').onclick=()=>answer(0)
  $('another').onclick=newRound
  $('blind').onclick=()=>{
    if(!test)return newRound()
    test=null
    view=desk?'room':'camera'
    open($('trial').value,t)
  }
  $('trial').onchange=()=>open($('trial').value,t)
  $('play').onclick=()=>play(!running)
  $('next').onclick=()=>step(1)
  $('prev').onclick=()=>step(-1)
  $('speed').onchange=()=>{stamp=performance.now()}
  $('mode').onchange=()=>show(true)
  $('reset').onclick=reset
  views.forEach(btn=>{btn.onclick=()=>mode(btn.dataset.view)})
  input.oninput=()=>seek(+input.value)
  jumps.forEach(btn=>{btn.onclick=()=>seek(+btn.dataset.tick)})
  document.addEventListener('visibilitychange',()=>{if(document.hidden)play(false)})

  function pick(x,y){
    play(false)
    pixel=limit(y,0,27)*48+limit(x,0,47)
    if(view!=='optical')mode('optical')
    else refresh()
  }
  for(const id of ['large','raw']) {
    $(id).onclick=ev=>{
      const {width:w,height:h,left,top}=$(id).getBoundingClientRect()
      const ratio=Math.min(w/48,h/28)
      const x=Math.floor((ev.clientX-left-w/2)/ratio+24)
      const y=Math.floor((ev.clientY-top-h/2)/ratio+14)
      if(x>=0&&x<48&&y>=0&&y<28)pick(x,y)
    }
  }
  $('raw').onkeydown=ev=>{
    const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1],Enter:[0,0]}[ev.key]
    if(!delta)return
    ev.preventDefault()
    ev.stopPropagation()
    const n=pixel??(24+14*48)
    pick(n%48+delta[0],Math.floor(n/48)+delta[1])
  }
  function expand(){
    const on=document.body.classList.toggle('expand')
    const hint=on?'Exit expanded view':'Expand replay'
    $('expand').setAttribute('aria-label',hint)
    $('expand').title=hint
    icon($('expand').querySelector('i'),on?'close':'expand')
    if(on&&test)mode('camera')
    refresh()
  }
  $('expand').onclick=expand
  function help(legal){
    play(false)
    $('instructions').hidden=legal
    $('licenses').hidden=!legal
    $('receipt').hidden=!!test
    dialog.showModal()
    dialog.scrollTop=0
    $('close').focus()
  }
  $('guide').onclick=$('methods').onclick=()=>help(false)
  $('legal').onclick=()=>help(true)
  $('close').onclick=()=>dialog.close()
  document.addEventListener('keydown',ev=>{
    if(dialog.open||loading||ev.metaKey||ev.ctrlKey||ev.altKey||ev.defaultPrevented)return
    if(ev.key==='Escape'&&document.body.classList.contains('expand')){expand();return}
    if(['SELECT','INPUT','TEXTAREA'].includes(ev.target.tagName))return
    if(ev.code==='Space'&&ev.target.tagName!=='BUTTON'){
      ev.preventDefault()
      play(!running)
    }else if(ev.key==='ArrowLeft'||ev.key==='ArrowRight'){
      ev.preventDefault()
      step(ev.key==='ArrowRight'?1:-1)
    }
  })
  document.fonts.ready.then(()=>{if(rec&&!test&&!loading)graph(t)})
  const resize=new ResizeObserver(()=>{
    if(!rec||loading)return
    if(view!=='camera')desk?.size()
    if(!test)graph(t)
    refresh()
  })
  resize.observe($('scene'))
  resize.observe($('plot'))
  study(master)
  if(canInspect) {
    window.replay={station,seek,mode,pick,open,play,
      read:()=>({t,view,pixel,running,rec,checks,test,loading})}
  }
  await open(master.files[0])
}
start().catch(fail)
