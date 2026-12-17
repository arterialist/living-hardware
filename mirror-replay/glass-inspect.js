import { bit, pixelCount, row } from './glass-data.js'
const $=id=>document.getElementById(id)
const colors=['#00675e','#ad391b']
const fmt=x=>x===0?'0':(x>0?'+':'−')+Math.abs(x).toFixed(2)
const stamp=k=>k*24+5

export function chart(rec,points,seek,time){
  const canvas=$('plot')
  const ctx=canvas.getContext('2d')
  const n=points.length
  const pad=47,end=12
  const hi=Math.max(1,Math.ceil(Math.max(...points.flat().map(Math.abs))))
  let w=0,h=0,t=0
  function nearest(x){
    return Math.min(n-1,Math.max(0,Math.round(x)))
  }
  const current=()=>Math.floor((t-5)/1200)
  function draw(now){
    t=now
    w=canvas.clientWidth
    h=canvas.clientHeight
    if(!w||!h)return
    const s=Math.min(2,devicePixelRatio||1)
    if(canvas.width!==Math.floor(w*s)||canvas.height!==Math.floor(h*s)){
      canvas.width=w*s
      canvas.height=h*s
    }
    ctx.setTransform(s,0,0,s,0,0)
    ctx.clearRect(0,0,w,h)
    const range=w-end-pad
    const zero=(h-4)/2, amp=zero-43
    const X=i=>pad+i/n*range
    const Y=v=>zero-v/hi*amp
    ctx.font='550 12px "DM Sans", sans-serif'
    const line=(x,y,x2,y2,color)=>{
      ctx.beginPath()
      ctx.moveTo(x,y)
      ctx.lineTo(x2,y2)
      ctx.strokeStyle=color
      ctx.stroke()
    }
    const text=(str,x,y,align='center')=>{
      ctx.textAlign=align
      ctx.fillStyle='#3d5954'
      ctx.fillText(str,x,y)
    }
    for(const side of [-1,1]){
      const top=side===1
      text(top?'Right':'Left',pad-10,top?27:h-22,'right')
      text((top?'+':'−')+hi,pad-10,Y(hi*side)+4,'right')
      line(pad,Y(hi*side),w-end,Y(hi*side),'#d2dcda')
      for(let k=0;k<3;k++){
        const start=X(20*k),limit=X(20*(k+1))
        const brain=rec.order[k]^Number(!top)
        ctx.fillStyle=colors[brain]
        ctx.fillRect(start,top?20:h-29,limit-start-1,5)
        if(top)text(time(24000*k),start,12,'left')
      }
    }
    for(let j=0;j<=3;j++)line(X(j*20),19,X(j*20),h-24,'#b9cbc6')
    line(pad,zero,w-end,zero,'#9aafa8')
    text('0',pad-10,zero+4,'right')
    text('4:48',w-end,12,'right')
    const cursor=pad+range*t/72000
    line(cursor,14,cursor,h-18,'#183835')
    const index=current()
    ctx.fillStyle='#e3ebe756'
    ctx.fillRect(X(index-.44),27,range/n*.88,h-58)
    const r=w<520?2.55:3.4
    points.forEach((pair,i)=>pair.forEach((v,j)=>{
      const x=pad+range*stamp(rec.probe[i])/72000
      const y=Y(v)
      const overlap=Math.abs(Y(pair[0])-Y(pair[1]))<r*1.8
      const size=r*(i===index?1.42:1)*(overlap?(j?.62:1.52):1)
      ctx.beginPath()
      if(j===0)ctx.arc(x,y,size,0,Math.PI*2)
      else {
        ctx.moveTo(x,y-size*1.21);ctx.lineTo(x+size*1.21,y)
        ctx.lineTo(x,y+size*1.21);ctx.lineTo(x-size*1.21,y);ctx.closePath()
      }
      ctx.fillStyle=colors[j]
      ctx.fill()
      ctx.strokeStyle='#fff'
      ctx.stroke()
    }))
    const [a,b]=points[index]||[0,0]
    $('probeRead').textContent=index<0?'No probe yet':'Probe '+time(stamp(rec.probe[index]),true)+'   ·   A '+fmt(a)+'   B '+fmt(b)
    $('axis').textContent='Right minus left, in signed pixels averaged over six command contrasts. Each dot sits at forecast time and uses a later outcome. Neither brain sees these comparisons.'
  }
  canvas.onclick=ev=>{
    const pos=(ev.clientX-canvas.getBoundingClientRect().left-pad)/(w-pad-end)
    seek(stamp(rec.probe[nearest(pos*n)]))
  }
  canvas.onkeydown=ev=>{
    if(!['ArrowLeft','ArrowRight'].includes(ev.key))return
    ev.preventDefault()
    ev.stopPropagation()
    seek(stamp(rec.probe[nearest(current()+(ev.key==='ArrowRight'?1:-1))]))
  }
  return draw
}

export function compare(rec,seek,motor,camera,time){
  const choices=rec.choices
  $('fork').hidden=!choices.length
  if(!choices.length)return
  const select=$('choice')
  select.replaceChildren()
  const category=c=>c.before===4?'Suppressed':c.after===4?'Recruited':'Redirected'
  for(const [i,c] of choices.entries()){
    select.add(new Option(time(c.frame*24,true)+' · '+(c.brain?'B':'A')+' · '+category(c),i))
  }
  // Follow time order. This selection never depends on benefit.
  select.selectedIndex=0
  function display(){
    const c=choices[select.selectedIndex]
    const mask=c.lost
    const samples=[c.before,c.after]
    const n=c.counts[c.before]-c.counts[c.after]
    const signal=Array.from({length:pixelCount},(_,i)=>bit(mask,i))
    const count=signal.reduce((a,b)=>a+b,0)
    for(const [j,lead] of samples.entries()){
      const image=row(c.results,lead)
      const message=lead===4?'No pulse':motor(rec,lead)
      const observed=c.real&&!j
      const name=j?'Alternative':observed?'Recorded':'Intact command'
      camera($(j?'after':'before'),image,i=>signal[i]?(image[i]>=128?[60,242,197]:[232,108,61]):null)
      $(j?'alternative':'command').textContent=name+' · '+message+' · '+c.counts[lead]+'/'+count+' bright'
    }
    $('gain').textContent='Net restoration '+(n>0?'+':'')+n+(Math.abs(n)===1?' pixel.':' pixels.')+' Green marks light restored, orange marks sites still dark. '+(c.real?'Both copies use the original timing and partner drive. Only the command changes.':'No new movement pulse was issued in the intact arm. The alternative uses a standard 576 ms pulse.')
    $('forkRule').textContent='All '+choices.length+' changed movement choices appear in order. The images come from physical copies 672 ms after the reference exposure. A missing site is dark, has a neural trace and lacks a prediction of light during a pause.'
    $('seek').onclick=()=>{seek(c.frame*24+8);$('instrument').scrollIntoView({block:'center'})}
  }
  select.onchange=display
  display()
}

export function study(master){
  const result=$('results')
  if(master.pilot) {
    result.textContent='This excluded pair tests the equipment. Its movements cannot tell us how often PAULA tracks a body change. The full experiment needs separate pairs, controls and a second execution.'
    return
  }
  const {studies:{blocks,admitted},matrix}=master
  const create=(name,words='',cls='')=>{
    const elem=document.createElement(name)
    elem.textContent=words
    elem.className=cls
    return elem
  }
  const names=[
    ['correspondence','Do forecasts favor the arm actually connected?'],
    ['following','Do forecasts follow both changes of arm?'],
    ['signed','Do both motor pairs get direction right on average?'],
    ['quantitative','Do the spikes predict the size of the change?'],
    ['predictive','Do forecasts beat every reference on real images?'],
    ['recruited','Can feedback change the next command?'],
    ['selection','Does visual feedback improve the choice of direction?'],
    ['body_specific_use','Do the same brains track and use their new body?'],
  ]
  const count=blocks[0].sustained+blocks[1].sustained
  result.append(create('h3',count+' of 32 pairs favored the connected arms throughout.'))
  result.append(create('p','For a pair to count, both brains must favor their own arm over the partner in the late half of all three periods. This is a comparison made after the trial. It gives neither brain an internal label for itself.'))
  for(let b=0;b<2;b++){
    const strip=create('div','','sample')
    let passed=0
    for(let i=0;i<16;i++){
      const n=b*16+i,id=String(n+1).padStart(2,'0'),pair=matrix[n]
      const k=pair.flat().filter(v=>v>0).length
      if(k===6)passed++
      const button=create('button',id,k===6?'complete':'')
      const boxes=create('span')
      for(const value of pair.flat()){
        boxes.append(create('i',value>0?'':value<0?'×':'–',value>0?'positive':value<0?'negative':'tie'))
      }
      button.append(boxes)
      const hint='Pair '+id+' · '+k+' of 6 strictly positive assignments'
      button.title=hint
      button.setAttribute('aria-label',hint)
      const key=id+'-cross'
      if(master.files.includes(key)){
        button.onclick=()=>{
          $('trial').value=key
          $('trial').dispatchEvent(new Event('change'))
          $('instrument').scrollIntoView({block:'center'})
        }
      }else button.disabled=true
      strip.append(button)
    }
    if(passed!==blocks[b].sustained)throw Error('Misreported pairs in block '+(b+1))
    result.append(create('h4','Block '+(b+1)+'   ·   '+passed+' of 16 pairs'),strip)
  }
  result.append(create('p','Each column is one period, from left to right. A is above B. Green favors the connected arm, × favors the other arm, and a dash marks a tie. Select a pair to open its recording.','detail'))
  const table=create('table'),head=create('thead'),title=create('tr')
  for(const name of ['Registered question','Block 1','Block 2']){
    const th=create('th',name)
    th.scope='col'
    title.append(th)
  }
  head.append(title)
  const body=create('tbody')
  for(const [k,name] of names){
    const row=create('tr'),th=create('th',name)
    th.scope='row'
    row.append(th)
    for(const per of blocks)row.append(create('td',per.passed[k]?'Pass':'Fail',per.passed[k]?'a':'b'))
    if(admitted[k]!==blocks.every(per=>per.passed[k]))throw Error('Study decision mismatch')
    body.append(row)
  }
  table.append(head,body)
  result.append(table)
  result.append(create('p','A claim requires both blocks to pass. Five historical pairs were scored separately. Each pair ran in nine conditions with a second execution in reverse software order. Repetitions add no new subjects.'))
  result.append(create('p','The mirror contains no mark. The task measures the relationship between commands and reflections. It cannot establish conscious self-recognition.'))
}
