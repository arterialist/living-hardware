import { ensure, row, muscle, report } from './measure.js'
import { names, motion, lead, time } from './chart.js'

const cache = new WeakMap()
const ids = [0,1,2,3,4]
const parts = [0,1,2,3]

function timeline(seq) {
  if (cache.has(seq)) return cache.get(seq)
  const starts = []
  for(let i=1;i<seq.action.rows;i++) {
    const t=seq.origin+i
    const a=muscle(seq,t)
    if (a>=0 && muscle(seq,t-1)!==a) starts.push(t)
  }
  cache.set(seq,starts)
  return starts
}

function decision(seq, start) {
  const t=start-seq.origin
  const q=1+24*Math.floor((start-10)/24)
  const r=q-seq.origin
  ensure(r>=1 && t-r>=9 && t-r<=32,'Decision phase')
  const action=muscle(seq,start)
  const pref=row(seq.preference,r+4).indexOf(1)
  const match=row(seq.match,r+5)
  const value=row(seq.forecasts.values,(q+4-seq.forecasts.at)/24)
  const reliability=names.map((_,b)=>report(seq,b,q-(seq.origin?15:17)))
  const support=row(seq.support,r+6)
  const bid=row(seq.triggers,t-2)
  const yes=row(seq.fired,t-1)
  ensure(bid[action] && yes[action] && bid.reduce((a,b)=>a+b)===1, 'Unexpected motor initiation')
  for(const i of parts) {
    const route=names.map((_,b)=>{
      const active=!!match[2*i+b]
      const valid=pref>=0 && reliability[b]>=5 && value[i*8+4*b+pref]>=5
      ensure(active===valid,'Forecast, preference or reliability phase')
      return active
    })
    ensure(route.some(Boolean)===!!support[i],'Motor support')
  }
  return { action, q, start, pref, match, value, reliability, support, bid, yes }
}

export function confirmDecisions(bundle) {
  let total=0
  for (const trial of bundle.trials) {
    for (const arm of trial.live) {
      for (const seq of [arm,...Object.values(arm.branches||{})]) {
        for (const start of timeline(seq)) {
          decision(seq,start)
          total++
        }
      }
    }
  }
  return total
}

function effects(live,tape,side,at,b) {
  const seq = side===b ? live : tape
  const x = row(seq.angle,at-seq.origin)
  const fired = parts.filter(i=>x[i>>1]*(i%2?1:-1)>=73)
  return fired.length ? fired.map(i=>motion[i]).join(', ') : 'None'
}

function cell(value,active) {
  const tone=value>=5?'asserted':'silent'
  return '<td class="'+tone+(active?' route':'')+'">'+value+'</td>'
}

function panel(c,live,tape,side,t,caption) {
  if (!c) return '<div><h3>'+caption+'</h3><p>No start yet in this window.</p></div>'
  const {start,action,pref,q,match,value,reliability,support}=c
  const headers=names.map((n,b)=>'<th scope="colgroup" colspan="4">Arm '+n+' · '+
    (reliability[b]==null?'Pending':reliability[b]+'/8')+'</th>').join('')
  const labels=names.map(()=>parts.map(i=>'<th scope="col">'+
    ['B−','B+','W−','W+'][i]+'</th>').join('')).join('')
  const rows=ids.map(i=>{
    const nums=names.map((_,b)=>parts.map(j=>cell(value[8*i+4*b+j],j===pref && i<4 && match[2*i+b])).join('')).join('')
    const choice=i===action?' class="chosen"':''
    return '<tr'+choice+'><th scope="row">'+lead(i)+'</th>'+nums+'</tr>'
  }).join('')
  const due = q+168
  const outcome = due>=live.origin+live.pose.rows ? 'Outside this recording' :
    t<due?'Due at '+time(due) : names.map((n,b)=>n+' '+effects(live,tape,side,due,b)).join(' · ')
  const active = parts.filter(i=>support[i]).map(i=>lead(i))
  return '<div><h3>'+caption+' · '+time(start)+'</h3><p>Preference at '+time(q+4)+' · '+
    (motion[pref]||'None')+'</p><table class="neuralGrid"><thead><tr><td></td>'+headers+
    '</tr><tr><th scope="col">Forecast</th>'+labels+'</tr></thead><tbody>'+rows+
    '</tbody></table><dl><dt>Support</dt><dd>'+(active.join(', ')||'None')+
    '</dd><dt>Proposal</dt><dd>'+lead(action)+' at '+time(start-2)+
    '</dd><dt>Accepted</dt><dd>'+time(start-1)+'</dd><dt>Output</dt><dd>'+
    lead(action)+' at '+time(start)+'</dd><dt>Sensed</dt><dd>'+outcome+'</dd></dl></div>'
}

export function microscope(node, seek, paint) {
  const panels = node.querySelector('.panels')
  const [back, forward] = node.querySelectorAll('button')
  let earlier=null, later=null, state=null, sources=[]
  node.ontoggle=()=>{ if(node.open)paint() }
  back.onclick=()=>seek(earlier)
  forward.onclick=()=>seek(later)
  return function inspect(seqs, tape, arm, t, compare, mode) {
    if(node.hidden || !node.open) return
    const target=compare?seqs:[seqs[arm]]
    const past = [], future = []
    const current = target.map(seq=>{
      const ticks=timeline(seq)
      const i=ticks.findLastIndex(a=>a<=t)
      if (i>=0) past.push(ticks[i]<t?ticks[i]:ticks[i-1]??-1)
      if (i+1<ticks.length) future.push(ticks[i+1])
      return i>=0 ? decision(seq,ticks[i]) : null
    })
    earlier=Math.max(-1,...past)
    later=Math.min(Infinity,...future)
    back.disabled=earlier<0
    forward.disabled=!Number.isFinite(later)
    const key=current.map(c=>c?[c.start,t>=c.q+168]:[-1]).join(',')
    if(state===key && sources.length===target.length && sources.every((s,i)=>s===target[i])) return
    const captions=compare ? ['Unchanged',mode==='exchange'?'Swapped':'Withheld'] : ['Arm '+names[arm]]
    panels.innerHTML=current.map((c,i)=>panel(c,target[i],tape,arm,t,captions[i])).join('')
    sources=target
    state=key
  }
}
