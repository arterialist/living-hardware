"""Physical calibration in simulation before any autonomous A3 trial."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

import mujoco
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.contingency_body import ASSET, HOME, SPAN, STEPS, COUNT, Body, mechanics

ZERO = (0,)*6


def records():
    m = mechanics()
    for level in (0.,.85):
        start = Body(m,load=level)
        for command in product((-1,0,1),repeat=6):
            trial = start.branch()
            for j,impulse in enumerate((command, ZERO, tuple(-v for v in command))):
                yield level,0,j,trial,impulse
        for corner in product((-1,1),repeat=6):
            trial = Body(m,HOME+SPAN*corner,load=level)
            invert = tuple(-v for v in corner)
            for j,impulse in enumerate((corner, ZERO,invert,invert,corner,ZERO)):
                yield level,1,j,trial,impulse
        for j in range(12):
            rng = np.random.default_rng(38000+j)
            trial = Body(m,HOME+SPAN*rng.uniform(-.99,.99,6),load=level)
            vector = np.array([1 if k==j%6 else -1 for k in range(6)])
            if j>=6:
                vector *= -1
            for k in range(128):
                yield level,2,k,trial,vector if k<64 else -vector
        # Fixed random history, changing load and simultaneous partner controls.
        trial = start.branch()
        rng = np.random.default_rng(39517)
        for k in range(2000):
            yield (level if k//64%2==0 else .85-level),3,k,trial,rng.integers(-1,2,6)


def calibration():
    rows = []
    h = sha256()
    for level,group,step,body,vector in records():
        before = body.encoder()
        r = body.advance(vector,load=level)
        h.update(r.samples)
        h.update(r.accepted)
        h.update(r.reading.position)
        changes = np.rint(r.samples[:,:6]/COUNT).astype(int)-before
        np.testing.assert_array_equal(changes[-1],r.reading.delta)
        earliest = np.where(abs(changes)>=8,np.arange(1,STEPS+1)[:,None],STEPS+1).min(0)
        rows.append([level,group,step,*vector,*r.reading.position,*r.reading.delta,*r.clipped,
                     *earliest, np.abs(r.samples[:,12:18]).max(), abs(r.samples[:,6:12]).max(),
                     r.samples[:,18].sum(),r.samples[:,19].min()])
    return h.hexdigest(), np.asarray(rows)


def report(rows):
    cmd,dc,clip = rows[:,3:9],rows[:,15:21],rows[:,21:27].astype(bool)
    moving = (cmd!=0)&~clip
    result = dict(turns=len(rows), substeps=len(rows)*STEPS,
                  peak_torque=rows[:,-4].max(), peak_velocity=rows[:,-3].max(),
                  contacts=int(rows[:,-2].sum()), min_clearance=rows[:,-1].min(),
                  held=int((cmd==0).sum()), held_max=int(np.abs(dc[cmd==0]).max()),
                  active=int(moving.sum()), active_min=int((dc*cmd)[moving].min()),
                  active_max=int((dc*cmd)[moving].max()),
                  first_event=np.percentile(rows[:,27:33][moving],[0,50,95,100]).tolist(),
                  clipped=int(clip.sum()), hold_adjustments=int(clip[cmd==0].sum()))
    for k in range(4,13):
        result[str(k)] = [int((dc*cmd<k)[moving].sum()),int((abs(dc[cmd==0])>=k).sum())]
    return result


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    destination.mkdir(parents=True,exist_ok=False)
    source = (Path(__file__),Path(__file__).resolve().parents[1]/"src/contingency_body.py",
              Path(__file__).resolve().parents[1]/"src/somatic_body.py",ASSET,*ASSET.parent.glob("assets/*"))
    digest,rows = calibration()
    np.savez_compressed(destination/"rows.npz",rows=rows)
    result = dict(digest=digest, mujoco=mujoco.__version__, numpy=np.__version__,
                  hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in source if p.is_file()},
                  outcome=report(rows))
    (destination/"record.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["outcome"])
