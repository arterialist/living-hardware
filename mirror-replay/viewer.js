import './style.css'
import { ensure, unpack, row, validate, muscle, report } from './measure.js'
import { microscope, confirmDecisions } from './activity.js'
import { studio } from './studio.js'
import { sensors, names, motion, lead, pulseTrain, stamp, time } from './chart.js'
import { evidence, methods } from './notes.js'

const $ = id=>document.getElementById(id)
const on = (id,fn)=>{ $(id).onclick=fn }
const paths = {
  play:'M7 4v16l13-8z', pause:'M8 5v14M16 5v14', prev:'M5 5v14M18 5v14l-10-7z',
  next:'M19 5v14M6 5v14l10-7z', arrow:'M3 12h17m-7-7 7 7-7 7', back:'M21 12H4m7-7-7 7 7 7',
  reset:'M3 11a9 9 0 1 1 2 7M3 4v7h7', plus:'M4 12h16M12 4v16', minus:'M4 12h16',
  info:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM12 11v5m0-9v.5',
  orbit:'M21 12c0 3-4 5-9 5S3 15 3 12s4-5 9-5 9 2 9 5Zm-6-4-3-3m0 4 3-1M12 3v18',
  close:'M5 5l14 14M19 5 5 19',
}
const icon = name => `<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"
 stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"
 fill="${name==='play'?'currentColor':'none'}"><path d="${paths[name]}"/></svg>`

function init(bundle, verified) {
  const main=document.querySelector('main')
  document.querySelectorAll('i[data-icon]').forEach(el=>el.outerHTML=icon(el.dataset.icon))
  $('boot').hidden=true
  main.hidden=false
  methods(bundle, verified)
  const inspect=microscope($('activity'),seek,paint)
  let index=0, arm=0, trial, host, guess, blind=true, compare=false
  let t=0, begin=0, end=0, clock=null, requested=false, range, drawing=true
  const trace = sensors($('sensors'))
  const scene = studio($('stage'),bundle.geometry,paint)
  $('schematic').hidden=!scene.schematic
  if (!bundle.study) $('rigName').textContent='Excluded pilot · MuJoCo'
  scene.preset('wide')

  function streams() {
    if (compare) return [host.branches.intact,host.branches[$('change').value]]
    return names.map((_,s)=>s===arm ? host : trial.tape[s])
  }

  function draw() {
    if (!drawing) return
    const seqs=streams()
    const frames=seqs.map(seq=>({seq,i:t-seq.origin,prior:host}))
    scene.draw(trial,frames)
    inspect(seqs,trial.tape[1-arm],arm,t,compare,$('change').value)
    const cells=seqs.map((seq,j)=>{
      if (blind) return ''
      if (compare) {
        const scores=names.map((n,i)=>n+' '+(report(seq,i,t)??report(host,i,seq.origin-2))+'/8')
        return '<small>Reliability</small><b>'+scores.join(' · ')+'</b>'
      }
      const v=report(host,j,t)
      return '<small>Reliability</small><b>'+(v===null?'Pending':v+' / 8')+'</b>'
    })
    trace(frames,t,range,cells)
    const command=compare ? seqs.map(s=>lead(muscle(s,t))).join(' / ') : lead(muscle(host,t))
    const s=compare ? seqs[0] : host
    const aim=motion[row(s.preference,t-s.origin).indexOf(1)] || 'None'
    $('readout').innerHTML='<span>Motor</span> <b>'+command+'</b> <span>Preference</span> <b>'+aim+'</b>'
    $('scrub').value=t
    $('scrub').setAttribute('aria-valuetext',time(t))
    $('clock').innerHTML=stamp(t)+'<span> / '+stamp(end)+'</span>'
    $('next').disabled=t===end
    $('prev').disabled=t===begin
  }

  function paint() {
    if (requested) return
    requested=true
    requestAnimationFrame(now=>{
      requested=false
      if (clock) {
        t=Math.min(end,clock.from+Math.floor(Math.max(0,now-clock.at)*Number($('speed').value)/4))
        if (t===end) pause()
        else paint()
      }
      draw()
    })
  }
  function pause() {
    clock=null
    $('play').innerHTML=icon('play')
    $('play').setAttribute('aria-label','Play')
  }
  function play() {
    if (t===end) t=begin
    clock={at:performance.now(),from:t}
    $('play').innerHTML=icon('pause')
    $('play').setAttribute('aria-label','Pause')
    paint()
  }
  function toggle() { if (clock) pause(); else play() }
  function seek(tick) {
    pause()
    t=Math.min(end,Math.max(begin,Math.round(tick)))
    paint()
  }
  function marker(label,tick) {
    if (tick==null || tick<begin || tick>end) return
    const el=document.createElement('button')
    el.className='text'
    el.textContent=label
    el.title='Jump to '+time(tick)
    el.onclick=()=>seek(tick)
    $('landmarks').append(el)
  }

  function update() {
    pause()
    const a=names[arm], b=names[1-arm]
    const alt=compare ? $('change').value : 'exchange'
    const swapping=alt==='exchange'
    const ev=host.event
    $('guess').hidden=!blind
    $('review').hidden=blind || compare
    $('compare').hidden=!compare
    $('details').hidden=blind
    $('activity').hidden=blind
    if (blind) $('activity').open=false
    $('alter').hidden=!ev
    $('trialChange').hidden=bundle.trials.length<2
    $('trialChange').textContent=index?'First example':'Second example'
    $('proof').open=false
    $('side0').textContent=compare?'1':'A'
    $('side1').textContent=compare?'2':'B'
    $('landmarks').replaceChildren()
    if (compare) {
      $('question').textContent=swapping?'What if the signals were swapped?':'What if the signals went missing?'
      $('explain').textContent='Two copies of arm '+a+' start from the same state. Only one feedback event changes.'
      $('name0').textContent='Unchanged'
      $('name1').textContent=swapping?'Swapped':'Withheld'
      const seq=host.branches.intact
      begin=seq.origin
      end=seq.end-1
      marker('Fork',begin)
      marker('Update',ev.p+9)
      marker('First changed command',ev[alt].changes.motor)
      marker('Original response',ev.intact.response.start)
      marker('Other response',ev[alt].response.start)
      marker('End',end)
    } else {
      begin=0
      end=trial.ticks-1
      $('question').textContent=blind?'Which arm can PAULA move?':
        (guess==null?'PAULA powers arm '+a+'.':guess===arm?'You found it. Arm '+a+' is powered.':'Arm '+b+' is the recording.')
      $('explain').textContent=blind?'One powered arm, one recording. PAULA senses base and wrist angles. Only you see the 3D view.':
        'Arm '+a+' responds to PAULA. Arm '+b+' follows an earlier run with the same starting rhythms.'
      names.forEach((_,j)=>$('name'+j).textContent=blind?'':j===arm?'Powered':'Recording')
      marker('Start',0)
      marker('First different command',trial.initial.time)
      if (!blind) {
        marker('First encoder difference from recording',host.separation)
        if (ev) {
          marker('Test movement',ev.start)
          marker('Outcome',ev.p)
          marker('Next response',ev.intact.response.start)
        }
      } else marker('Halfway',Math.floor(trial.ticks/2))
    }
    $('shortcut').hidden=blind||compare||!bundle.motion
    if (!blind) evidence(trial, arm, compare, alt)
    $('origin').textContent=(bundle.study?'Birth '+trial.pair.seed:'Excluded engineering run')+
      ' · '+(trial.rig.posts?'Posts':'Free motion')
    $('scrub').min=begin
    $('scrub').max=end
    t=Math.min(end,Math.max(begin,t))
    pulseTrain($('pulses'),compare?streams():[host],begin,end)
    paint()
  }

  function open(i,side) {
    index=i
    trial=bundle.trials[i]
    arm=side
    host=trial.live[side]
    blind=true
    compare=false
    guess=null
    t=0
    let peak=0
    for (const seq of [...trial.live,...trial.tape,...trial.live.flatMap(l=>Object.values(l.branches||{}))])
      for (const x of seq.angle) peak=Math.max(peak,Math.abs(x))
    range=Math.max(100,Math.ceil(peak/50)*50)
    $('sensors').title='Encoder counts over 4 s. Same scale throughout this pair, ±'+range+' counts.'
    update()
  }
  function choose(side=null) {
    guess=side
    blind=false
    update()
  }
  function random(i) {
    open(i, crypto.getRandomValues(new Uint8Array(1))[0]&1)
  }
  function compareWith(alt) {
    ensure(host.event,'No eligible receipt')
    $('change').value=alt
    compare=true
    t=host.event.p+1
    update()
  }

  on('guess0',()=>choose(0))
  on('guess1',()=>choose(1))
  on('reveal',()=>choose())
  on('again',()=>random(index))
  on('trialChange',()=>random(1-index))
  on('swap',()=>{
    host=trial.live[arm=1-arm]
    guess=null
    update()
  })
  on('alter',()=>compareWith('exchange'))
  on('back',()=>{ compare=false; update() })
  $('change').onchange=update
  const reset=()=>{ $('view').value='wide'; scene.preset('wide') }
  on('reset',reset)
  on('out',()=>scene.orient(0,0,.84))
  on('in',()=>scene.orient(0,0,1/.84))
  $('view').onchange=e=>scene.preset(e.target.value)
  $('scrub').oninput=e=>seek(Number(e.target.value))
  $('speed').onchange=()=>{ if (clock) play() }
  on('play',toggle)
  on('next',()=>seek(t+1))
  on('prev',()=>seek(t-1))
  document.addEventListener('visibilitychange',()=>{ if (document.hidden) pause() })
  function notes(scroll=false) {
    pause()
    $('notes').showModal()
    $('notes').scrollTop=scroll?$('statistics').offsetTop-45:0
  }
  on('guide',()=>notes())
  on('method',()=>notes(true))
  $('notes').onclick=e=>{
    const b=$('notes').getBoundingClientRect()
    if (e.target===$('notes')&&(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)) $('notes').close()
  }

  window.addEventListener('keydown',e=>{
    if ($('notes').open || e.altKey || e.ctrlKey || e.metaKey || e.target.matches('select,input')) return
    const stage=e.target===$('stage')
    switch(e.key) {
      case 'ArrowLeft': stage?scene.orient(-8):seek(t-1); break
      case 'ArrowRight': stage?scene.orient(8):seek(t+1); break
      case 'ArrowUp': if (!stage) return; scene.orient(0,8); break
      case 'ArrowDown': if (!stage) return; scene.orient(0,-8); break
      case '=': case '+': scene.orient(0,0,1/.84); break
      case '-': scene.orient(0,0,.84); break
      case 'Home': stage?reset():seek(begin); break
      case 'End': if (stage) return; seek(end); break
      case ' ': if (e.target.matches('button,summary')) return; toggle(); break
      default: return
    }
    e.preventDefault()
  })
  random(0)
  new ResizeObserver(()=>{
    pulseTrain($('pulses'),compare?streams():[host],begin,end)
    paint()
  }).observe($('instrument'))
  // Deterministic inspection of the already recorded data, including for film capture.
  if (location.hash==='#inspect') {
    window.replay={
      open,choose,compareWith,seek,
      frame(tick) { seek(tick); draw() },
      draw,scene,
      read:()=>({ t, begin, end, arm, index, compare, blind, verified, event:host.event, first:trial.initial })
    }
  }
  draw()
  main.dataset.ready='yes'
}

async function start() {
  const bytes=Uint8Array.from(atob($('data').textContent),x=>x.charCodeAt(0))
  $('data').remove()
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
  const raw=await new Response(stream).arrayBuffer()
  const hash=await crypto.subtle.digest('SHA-256',raw)
  const actual=Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('')
  ensure(actual===$('hash').textContent,'Data integrity check failed')
  const bundle=JSON.parse(new TextDecoder().decode(raw),unpack)
  init(bundle,{...validate(bundle), decisions:confirmDecisions(bundle)})
}
start().catch(error=>{
  console.error(error)
  document.querySelector('main').hidden=true
  $('boot').hidden=false
  $('boot').textContent='Unable to open this recording. '+error.message+
    '. Use the original file in a recent Safari, Firefox or Chrome browser.'
})
