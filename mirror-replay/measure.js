import { Group, Quaternion, Vector3 } from 'three'

export function ensure(ok, message) {
  if (!ok) throw new Error(message)
}

const arrays = { '<f8': Float64Array, '<f4': Float32Array, '<u2': Uint16Array, '<i2': Int16Array, '|u1': Uint8Array }
export function unpack(_key, obj) {
  if (!obj?.dtype) return obj
  const type = arrays[obj.dtype]
  const result = new type(Uint8Array.from(atob(obj.data), ch => ch.charCodeAt(0)).buffer)
  const [rows, ...tail] = obj.size
  result.cols = tail.reduce((n, x) => n*x, 1)
  result.rows = rows
  ensure(result.length === result.cols*rows, 'Truncated recording')
  return result
}

export const row = (x, i) => x.subarray(i*x.cols, (i+1)*x.cols)

export function skeleton(geometry, trial) {
  const root = new Group()
  const links = []
  const joints = []
  const parts = []
  const delta = new Quaternion()
  function group(template, parent) {
    const g = new Group()
    g.name = template.name
    g.position.fromArray(template.xyz)
    g.quaternion.fromArray(template.rotation)
    parent.add(g)
    return g
  }
  for (const [i, body] of geometry.bodies.entries()) {
    const g = group(body, i ? links[body.parent] : root)
    if (body.joint >= 0) joints.push({
      id: body.joint, axis: new Vector3(...body.axis), rest: g.quaternion.clone(), g,
    })
    links.push(g)
  }
  for (const template of geometry.shapes) {
    const id = trial.indices[template.name]
    if (template.kind === 'post' && !trial.rig.posts) {
      ensure(id === undefined, 'Extraneous contact geometry')
      continue
    }
    ensure(Number.isInteger(id), 'Missing geometry')
    const g = group(template, links[template.body])
    if (template.kind === 'post') g.position.fromArray(trial.posts[template.name])
    parts.push({ id, g, template })
  }
  function pose(seq, i) {
    const a = row(seq.pose, i)
    ensure(a.length === 6, 'Missing body sample')
    for (const j of joints) j.g.quaternion.copy(j.rest).multiply(delta.setFromAxisAngle(j.axis, a[j.id]))
  }
  return { root, links, parts, pose }
}

function verifyPoses(rig, seq) {
  let worst = 0
  for (const sample of seq.verify) {
    rig.pose(seq, sample.at)
    rig.root.updateMatrixWorld(true)
    for (const { id, g } of rig.parts) {
      const m = g.matrixWorld.elements
      for (let k=0; k<3; k++) {
        worst = Math.max(worst, Math.abs(m[12+k]-sample.positions[id][k]))
        for (let j=0; j<3; j++) {
          worst = Math.max(worst, Math.abs(m[4*j+k]-sample.axes[id][3*k+j]))
        }
      }
    }
  }
  ensure(worst < 1e-11, 'Body pose does not match MuJoCo')
  return worst
}

export function report(seq, bank, tick) {
  const stream = seq.reliability
  const i = Math.floor((tick-stream.at)/24)
  return i < 0 ? null : stream.values[2*i+bank]
}

export function muscle(seq, tick) {
  return row(seq.action, tick-seq.origin).indexOf(1)
}

export function validate(bundle) {
  let worst = 0, count = 0
  for (const trial of bundle.trials) {
    const rig = skeleton(bundle.geometry, trial)
    for (let s=0; s<2; s++) {
      const host = trial.live[s]
      const arm = trial.tape[s]
      ensure(host.pose.rows === trial.ticks && arm.pose.rows === trial.ticks, 'Incomplete arm')
      for (const seq of [host, arm, ...Object.values(host.branches || {})]) {
        worst = Math.max(worst, verifyPoses(rig, seq))
        count += seq.verify.length
        const n = seq.pose.rows
        for (const [stream, phase] of [[seq.reliability, seq.origin ? 10 : 8],[seq.forecasts,5]]) {
          const delay = (phase-seq.origin%24+24)%24
          ensure(stream.at===seq.origin+delay && stream.values.rows===Math.ceil((n-delay)/24),
            'Report timing mismatch')
        }
        ensure([seq.angle, seq.action, seq.preference].every(a => a.rows === n), 'Clock mismatch')
        for (let i=0; i<n; i++) {
          for (const j of [0,1]) {
            const q = seq.pose[i*6+4*j]
            ensure(Math.round(q*2048/Math.PI) === seq.angle[i*2+j], 'Encoder mismatch')
          }
          if (seq === host.branches?.intact) {
            const t = seq.origin+i
            ensure(muscle(seq,t) === muscle(host,t), 'Control pulse mismatch')
            for (let j=0; j<6; j++) ensure(seq.pose[i*6+j] === host.pose[t*6+j], 'Control mismatch')
            if (i>=8) for (const b of [0,1]) {
              ensure(report(seq,b,t) === report(host,b,t-2), 'Uncompensated report phase')
            }
          }
        }
      }
      let depart = -1
      for (let i=0; i<trial.ticks; i++) {
        const current = muscle(host,i), old = muscle(arm,i)
        if ((current===4 ? -1 : current) !== (old===4 ? -1 : old)) { depart=i; break }
      }
      ensure(depart === trial.initial.time, 'Incorrect first departure')
      if (host.branches) {
        for (const [key, seq] of Object.entries(host.branches)) {
          const cell = host.event[key]
          const t = host.event.p+9
          ensure(cell.new.every((v,b) => report(seq,b,t) === v), 'Wrong reliability report')
          if (cell.response.start !== -1)
            ensure(muscle(seq,cell.response.start) === cell.response.action, 'Wrong response')
        }
      }
    }
  }
  return { count, worst }
}
