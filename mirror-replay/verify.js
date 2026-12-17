// Test a real export with both successful reconstruction and injected failures.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { validate, unpack } from './measure.js'
import { confirmDecisions } from './activity.js'

const bundle = JSON.parse(readFileSync(process.argv[2], 'utf8'), unpack)
const poses = validate(bundle)
const decisions = confirmDecisions(bundle)
assert(decisions>0)
const trial=bundle.trials[0], arm=trial.live[0]
const pivot=trial.indices.bead
arm.verify[0].positions[pivot][0]+=.001
assert.throws(()=>validate(bundle), /Body pose/)
arm.verify[0].positions[pivot][0]-=.001
arm.angle[14]+=1
assert.throws(()=>validate(bundle), /Encoder mismatch/)
arm.angle[14]-=1
const proposals=arm.triggers.slice()
arm.triggers.fill(0)
assert.throws(()=>confirmDecisions(bundle), /motor initiation/)
arm.triggers.set(proposals)
assert.equal(confirmDecisions(bundle),decisions)
const subject=bundle.trials.flatMap(t=>t.live).find(s=>s.event)
if (subject) {
  for (const branch of Object.values(subject.branches)) {
    for (const offset of [-2, 1]) {
      branch.reliability.at+=offset
      assert.throws(()=>validate(bundle), /Report timing/)
      branch.reliability.at-=offset
    }
  }
}
assert.equal(validate(bundle).count,poses.count)
console.log({ ...poses, decisions })
