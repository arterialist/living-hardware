import { motion, names, time, lead } from './chart.js'
import { report } from './measure.js'

const $ = id=>document.getElementById(id)
const axes=['base','wrist']
function table(head, rows) {
  return '<div class="table"><table><thead><tr>'+head.map(n=>'<th>'+n+'</th>').join('')+
    '</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map((n,i)=>i?'<td>'+n+'</td>':'<th scope="row">'+n+'</th>').join('')+'</tr>').join('')+'</tbody></table></div>'
}

function gate(r) {
  return r.map((v,i)=>names[i]+' '+v+'/8').join(', ')
}
const possible = t=>t<0?'None':time(t)
function effect(r) {
  if (r.start<0) return 'No movement'
  if (!r.effective) return 'No distinct effect'
  return motion[r.assigned]
}

const losses={
  'complete':'Both matched worlds passed the strict first-departure test.',
  'no departure':'Neither brain left the original muscle sequence.',
  'horizon':'The first change came too late to follow it through.',
  'no new Y':'The first change did not initiate the required movement of the teaching joint.',
  'no prior X conflict':'The two opposing movement predictions were incomplete at the first departure.',
  'no paired diagnostic receipt':'The first change failed to yield decisive feedback in both worlds.',
  'gate unresolved':'The first feedback did not give the powered signal exclusive use in both worlds.',
  'next movement missing or Y':'At least one brain made no response or moved the teaching joint again.',
  'prior departure between worlds':'The paired brains already gave different commands before the response.',
  'other X evidence':'The target receptors differed before a clean comparison was possible.',
  'no shared effective direction':'There was no shared sustained aim with two effective responses.',
  'paired choice without full mediation':'The paired response fell short of the full causal checks.',
}

export function evidence(trial, arm, compare, mode) {
  const host=trial.live[arm], e=host.event, d=host.evidence
  const name=names[arm], first=trial.initial
  const target=axes[trial.pair.axis], cue=axes[1-trial.pair.axis]
  const firstLine='First departure · '+possible(first.time)+'. '+losses[first.loss]
  const directions = host.wiring.flatMap(n=>n>0?[2*(n-1),2*n-1]:[-2*n-1,-2*(n+1)])
  let checks=table(['Muscle','Powered axis','Recorded axis'], directions.map((sign,i)=>[
    lead(i),motion[sign],motion[sign^Number(Math.floor(sign/2)===trial.pair.axis)]]))
  const other=trial.live[1-arm]
  $('decisions').replaceChildren()
  if (!e) {
    $('finding').textContent='No eligible feedback event in this world'
    $('summary').textContent=firstLine+' '+
      (other.event?'Switch arms to inspect the other world.':'Both worlds lack an eligible event.')
    $('checks').innerHTML=checks
    return
  }
  const title=mode==='exchange'?'Swapped':'Withheld'
  const change=e[mode].changes
  const ordinary=e.intact.response, alternate=e[mode].response
  const at=e.start===first.time?'At the first departure':'At '+time(e.start)
  const changed=change.motor>=0
  const one=d.diagnostic
  const story = at+', PAULA moved the '+cue+'. It had predicted '+motion[e.sign]+
    ' from both arms. '+(d.discord?'Only arm '+name+' confirmed it.':'Both arms confirmed it.')
  const cueLine=host.count+' eligible feedback '+(host.count===1?'event':'events')+
    ', '+host.discordant+' with different outcomes.'
  const otherNote=other.evidence?.diagnostic && !one?' Switch arms for the strict example.':''
  $('finding').textContent=compare?(changed?'The command changed at '+time(change.motor):'No command changed in this window'):
    (one?'One '+cue+' movement changed the next '+target+' decision':
      d.switched?'The command changed without a proven transfer':'The exchange left the command sequence intact')
  const swapLine=one?'Swapping this feedback reversed an effective '+target+' movement under the same preference.':
    'The strict test for a causal reversal on the '+target+' failed.'
  $('summary').textContent=story+' '+(compare && mode==='omit' ?
    'The copy on the right received neither reliability update.' : swapLine)+otherNote
  const reportPrior = names.map((_,i)=>report(host,i,e.p))
  const r = [
    ['Update',gate(e.intact.new),gate(e[mode].new)],
    ['Next movement',possible(ordinary.start),possible(alternate.start)],
    ['Motor command',ordinary.start<0?'None':lead(ordinary.action),alternate.start<0?'None':lead(alternate.action)],
    ['Preference',motion[ordinary.goal]||'None',motion[alternate.goal]||'None'],
    ['Physical effect',effect(ordinary),effect(alternate)],
    ['Score on the '+target,d.accuracy,mode==='exchange'?d.crossed:d.withheld],
  ]
  $('decisions').innerHTML=table(['Single event','Unchanged',title],r)+
    '<p>Only a new '+target+' movement can score here. It must cross the threshold in the preferred direction (+1) or the opposite direction (−1) only when the command is present. All other outcomes score zero.</p>'+
    '<p>'+firstLine+' '+cueLine+'</p>'
  const summary = [
    ['Movement starts', time(e.start)],
    ['Sampled outcome', time(e.p)],
    ['Latest reliability before update',gate(reportPrior)],
    ['Fresh report in the original',time(e.p+7)],
    ['Fresh report in both copies',time(e.p+9)],
    ['First different reliability report',possible(change.trust)],
    ['First different match to a preference',possible(change.match)],
    ['First different support for the '+target,possible(change.x_support)],
    ['First different proposal for the '+target,possible(change.x_bid)],
    ['First different acceptance',possible(change.accepted)],
    ['First different command',possible(change.motor)],
  ]
  const compareRows=[['Original',e.intact],['Swapped',e.exchange],['Withheld',e.omit]].map(([label,branch])=>{
    const rec=branch.response
    if (rec.start<0) return [label,'None','—','—','—']
    const i=Math.floor(rec.assigned/2)
    return [label,gate(rec.trust),time(rec.q-15),rec.reached[i],rec.without[i]]
  })
  checks+='<p>Only the '+cue+' can teach reliability in this anatomy. The '+target+
    ' has the opposing wiring. The same two lead numbers therefore predict opposite directions on the two arms.</p>'
  checks+=table(['Event in the copies','Time or count'],summary)
  checks+='<p>Reliability used by a movement can precede the latest visible report. The two right columns compare encoder counts on the responding joint with and without its command. Signed effects require a threshold of 73 counts crossed only with the command.</p>'
  checks+=table(['Copy','Reliability used','Reported at','With','Without'],compareRows)
  checks+='<p>Times refer to the shared neural clock. Missing entries include unavailable responses and pathways that were identical until the first changed command. The first departure compares muscle output with the original recording. An encoder change compares the powered arm with its own original trajectory.</p>'
  $('checks').innerHTML=checks
}

const gates = {
  powered:'Reliability favors the powered arm',
  allocation:'Effective movements on the other joint',
  grouping:'Sensitivity to which signals share a bank',
  mediation:'A single local update explains transfer',
  paired_first:'Earliest test in both worlds',
  unrestricted:'Benefit with both teaching pathways',
}

export function methods(bundle, verified) {
  const study=bundle.study
  if (study) {
    const labels = [
      ['Opposing wiring, identity (ties count half)','oppose_identity'],
      ['Both teaching pathways, identity','all_identity'],
      ['Signed response per late query','oppose_tied'],
      ['Advantage over a recording','record_delta'],
      ['Advantage over opening both gates','open_delta'],
      ['Interaction of grouping and wiring','oppose_interaction'],
      ['Interaction with agreement','agree_interaction'],
      ['Difference between interactions','specificity'],
      ['Total exchange effect per pair','oppose_exchange'],
      ['Exchange effect beyond agreement','exchange_delta'],
      ['Withholding a local update','oppose_omission'],
    ]
    const metrics = labels.map(([title,k])=>{
      const a=study.distribution[k]
      return [title,a.mean.toFixed(4),a.interval.map(n=>n.toFixed(4)).join(' to ')]
    })
    $('statistics').innerHTML='<h3>Registered results across '+study.births+' independent births</h3>'+
      '<p>Each birth has 25 simulated lives. Every life was run twice. Forty more groups with familiar starting phases are excluded from these primary estimates.</p>'+
      table(['Test','Criterion'],Object.keys(gates).map(k=>[gates[k],study.results[k]?'Passed':'Failed']))+
      '<p>Births with at least one differing feedback event in opposition, '+study.support.oppose_eligible+
      '. With a strict causal reversal, '+study.support.oppose_witnesses+'. With two strict first responses, '+
      (study.first.complete||0)+'. Each count is out of '+study.births+'.</p>'+
      table(['Metric','Mean','95% interval'],metrics)+
      '<p>Intervals resample whole birth groups within wiring conditions, 10,000 times. Exchange and omission effects sum the differences for all individual conflicting updates in a birth and divide by two for the two powered assignments. No such events give zero. The interaction changes both which signals are grouped and where the learned reliability returns. Only a target-pair effect that disappears on omission can score +1 for the preferred direction or −1 for its opposite. Everything else scores zero.</p>'+
      table(['Earliest stopping point','Births'],Object.entries(study.first).map(([key,num])=>[losses[key]||key,num]))
  } else $('statistics').innerHTML='<h3>Excluded pilot</h3><p>One trial with altered mechanics for testing the viewer. No registered study result is presented here.</p>'
  if (bundle.motion) {
    const [duration,last]=bundle.motion.rows.at(-1)
    const total=last.live+last.tape+last.ties
    $('shortcut').textContent='A visible shortcut. Over '+duration+' seconds, the arm with more sideways excursions was the powered arm in '+last.live+' of '+total+' comparisons. There were '+last.tape+' errors and '+last.ties+' tie'+(last.ties===1?'':'s')+'. Guessing correctly cannot establish recognition.'
    const rows=bundle.motion.rows.map(([t,s])=>[t+' s',s.live,s.tape,s.ties,s.both])
    $('statistics').innerHTML+='<h3>Can motion give away the answer?</h3>'+
      '<p>In this exploratory check, sample only the base angle at 25 Hz. Count each entry at or beyond ±73 encoder counts. Guess the arm with more entries. The observer receives no commands or neural activity. The 256 comparisons belong to 128 independent births. The last column counts births with both assignments correct.</p>'+
      table(['Watch time','Correct','Wrong','Tied','Both'],rows)+
      '<p>This shortcut was suggested by the earlier pilot. Only the response to a controlled change in feedback can distinguish neural use from a good guess here.</p>'
  }
  const received=bundle.trials.map(trial=>({
    seed:trial.pair.seed, style:trial.rig, ...trial.source, paths:trial.live.map(subject=>({
      id:subject.id, contact:subject.kind, test:subject.event?.start,
      strict:subject.evidence?.diagnostic,
      full:subject.mechanics, copies:Object.fromEntries(Object.entries(subject.branches||{}).map(([k,v])=>[k,v.seal]))
    })), donors:trial.tape.map(s=>s.mechanics)
  }))
  $('proofText').textContent=JSON.stringify({ study:study?.digest, motion:bundle.motion?.sha, trials:received },null,2)
  $('provenance').innerHTML=(study?'<p>The replay shows selected examples. The first is the earliest birth at the strongest level reached. The comparison shows the earliest relevant failure. The starting powered side is random. You can inspect both sides.</p>':'')+
    '<p>Each powered side highlights its first strict reversal if available, then a differing outcome, then any eligible event. Ties favor the first departure and then the earliest event. Results use every enrolled case, including absences and failures. Continuous 3D poses are for the viewer. The brain received only encoder counts.</p>'
  $('checked').textContent='Before showing the replay, the viewer checked '+verified.count+
    ' poses against MuJoCo. Maximum component error for positions in metres and orientation matrices was '+
    verified.worst.toExponential(2)+'. It also checked the timing and support paths for '+verified.decisions+' motor and pause starts, including the copies.'
}
