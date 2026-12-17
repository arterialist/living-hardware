import { muscle } from './measure.js'

export const names = ['A','B']
export const motion = ['base −','base +','wrist −','wrist +']
export const lead = a => a<0?'Quiet':a===4?'Pause':'Lead '+(a+1)
export const time = t => (t*.004).toFixed(3)+' s'
export const stamp = t => {
  const ms = t*4
  return String(Math.floor(ms/60000)).padStart(2,'0')+':'+String(Math.floor(ms/1000)%60).padStart(2,'0')+
    '.'+String(ms%1000).padStart(3,'0')
}

function chart(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight
  const r = Math.min(devicePixelRatio||1,2)
  if (canvas.width!==Math.round(w*r) || canvas.height!==Math.round(h*r)) {
    canvas.width=Math.round(w*r)
    canvas.height=Math.round(h*r)
  }
  const c = canvas.getContext('2d')
  c.setTransform(r,0,0,r,0,0)
  c.clearRect(0,0,w,h)
  return [c,w,h]
}

// Separate vertical axes prevent one signal obscuring the other.
function history(canvas, seq, previous, tick, range) {
  const [c,w,h] = chart(canvas)
  c.lineWidth=1
  const low=Math.max(tick-1000,0)
  const x=t=>w-3-(tick-t)*(w-6)/1000
  for (let j=0; j<2; j++) {
    const centre=(j+.5)*h/2
    c.beginPath()
    c.moveTo(0,centre); c.lineTo(w,centre)
    c.strokeStyle='#ccd6d2'; c.stroke()
    c.strokeStyle=c.fillStyle=j===0?'#086961':'#ad4721'
    c.beginPath()
    let last
    for (let t=low;t<=tick;t++) {
      const signal = t<seq.origin ? previous : seq
      const idx=2*(t-signal.origin)+j
      last=centre-signal.angle[idx]/range*h*.21
      c.lineTo(x(t),last)
    }
    c.lineWidth=1.8
    c.stroke()
    c.beginPath(); c.arc(x(tick),last,2.8,0,2*Math.PI); c.fill()
    c.lineWidth=1
  }
}

function signed(z) { return (z>0?'+':z===0?'':'−')+Math.abs(z) }

export function sensors(root) {
  const tiles = [0,1].map(()=> {
    const d=document.createElement('div')
    d.className='bank'
    d.innerHTML=`<div class="counts"><div>Base <b></b></div><div>Wrist <b></b></div></div>
      <canvas class="signals" aria-label="Four seconds of encoder history"></canvas>
      <div class="neural"></div>`
    root.append(d)
    const [x,y]=d.querySelectorAll('b')
    const trace=d.querySelector('canvas')
    const cells=d.querySelector('.neural')
    return ({seq,i,prior}, t, range, value)=>{
      x.textContent=signed(seq.angle[2*i])
      y.textContent=signed(seq.angle[2*i+1])
      history(trace,seq,prior,t,range)
      if (cells.innerHTML!==value) cells.innerHTML=value
      cells.hidden=!value
    }
  })
  return (frames,t,range,info)=>tiles.forEach((update,j)=>update(frames[j],t,range,info[j]))
}

export function pulseTrain(canvas, streams, begin, end) {
  const [c,w,h] = chart(canvas)
  if (w < 1) return
  const x = i => (i-begin)*(w-14)/Math.max(1,end-begin)+7
  const dy=h/streams.length
  for (const [idx,seq] of streams.entries()) {
    // Envelope of the actual pulses, with a gap for pauses or silence.
    c.fillStyle = idx===0?'#28685f':'#a34726'
    const rowHeight = dy/4
    for (let i=Math.max(seq.origin,begin);i<=end;i++) {
      const a=muscle(seq,i)
      if (a<0 || a>=4) continue
      const y=dy*idx+a*rowHeight
      c.fillRect(x(i),y,Math.max(.75,x(i+1)-x(i)),Math.max(rowHeight-.5,1))
    }
  }
}
