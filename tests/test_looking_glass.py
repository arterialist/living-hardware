"""Independent ray checks, actuator isolation, and unprocessed optical input."""
from dataclasses import replace

import mujoco as mj
import numpy as np
import pytest

from scripts.armature_trace import snapshot
from scripts.glass_acquisition import live
from src.looking_glass import (GLASS, HEIGHT, PRIMARY, REFLECTED, WIDTH, Camera, Lens,
                               Pair, scene, xml)
from src.visual_self import currents, visual


CABLE = ((1, 2), (-2, 1))
LENSES = (Lens(), Lens(.015, .19, -.45, -1., 6., 3.), Lens(-.015, .23, -.44, 1., 6., -3.))


@pytest.mark.parametrize("lens", LENSES)
def test_each_pixel_bounces_on_actual_face(lens):
    m = scene(lens)
    pair = Pair(m, CABLE)
    cam = Camera(m, lens)
    for _ in range(175):
        pair.step(np.eye(4)[[0, 1]])
    d = pair.data
    before = snapshot(pair)
    ids, distance, normals = cam.cast(d)
    obj = np.empty(1, np.int32)
    face, other = np.empty(3), np.empty(3)
    for i, v in enumerate(cam.rays):
        leg = mj.mj_ray(m, d, cam.eye, v, PRIMARY, True, -1, obj, face)
        assert obj[0] == cam.id and abs(leg-cam.depth[i]) < 1e-10
        surface = cam.eye+leg*v
        assert abs((surface-GLASS)@face) < 1e-10
        turned = v-2*np.dot(v, face)*face
        leg2 = mj.mj_ray(m, d, surface, turned, REFLECTED, True, -1, obj, other)
        assert ids[i] == obj[0]
        if obj[0] >= 0:
            assert abs(distance[i]-leg-leg2) < 1.e-9
            assert np.max(abs(other-normals[i])) < 1.e-8
    assert np.array_equal(before, snapshot(pair))
    assert np.array_equal(cam.expose(d), cam.expose(d))
    assert np.linalg.det(cam.axes) < 0
    assert (cam.rays[:, 0].reshape(HEIGHT, WIDTH)[:, 0] >
            cam.rays[:, 0].reshape(HEIGHT, WIDTH)[:, -1]).all()


def test_finite_primary_and_secondary_apertures():
    lens = Lens()
    with pytest.raises(ValueError, match="aperture"):
        Camera(scene(), replace(lens, horizontal=150.))
    for y, error in [(-.56, "primary path"), (-.79, "behind mirror")]:
        box = (f'<geom type="box" pos="0 {y} .21" size=".055 .005 .055" '
               'group="2" conaffinity="0" contype="0"/>')
        m = mj.MjModel.from_xml_string(xml(lens).replace("</worldbody>", box+"</worldbody>"))
        with pytest.raises(ValueError, match=error):
            Camera(m).expose(Pair(m, CABLE).data)


def test_coils_optical_age_and_independence():
    m = scene()
    base = Pair(m, CABLE)
    cam = Camera(m)
    zero = np.zeros((2, 4))
    rest, first, second = base.fork(), base.fork(), base.fork()
    for _ in range(240):
        rest.step(zero)
        first.step(np.stack((np.eye(4)[0], zero[0])))
        second.step(np.stack((zero[1], np.eye(4)[3])))
    assert not first.data.ncon and not second.data.ncon
    assert np.allclose(rest.data.qpos[6:], first.data.qpos[6:], atol=1e-12, rtol=0)
    assert np.allclose(rest.data.qpos[:6], second.data.qpos[:6], atol=1e-12, rtol=0)
    image = cam.expose(rest.data) >= 128
    for other in (first, second):
        assert not np.array_equal(image, cam.expose(other.data) >= 128)
    d = mj.MjData(m)
    d.qpos[:] = base.settling[-2, :12]
    mj.mj_forward(m, d)
    # Euler updates the integration state after the positions used by the rays.
    assert np.array_equal(d.geom_xpos, base.data.geom_xpos)
    assert np.array_equal(d.geom_xmat, base.data.geom_xmat)
    assert np.array_equal(cam.expose(d), cam.expose(base.data))
    assert first.data.time == pytest.approx(2+.004*240)
    assert np.all(first.data.ctrl == [-1., 0., 0., 0.])
    with pytest.raises(ValueError, match="muscle"):
        first.step(np.ones((2, 4)))


def test_both_receive_the_same_exposure_with_no_labels():
    m = scene()
    cam = Camera(m)
    # Same phase and no proprioception. Even unlike cabling cannot break equality.
    p = visual(9064)
    n = 24*40
    raw = live((p, p), [cam]*(n//24), Pair(m, CABLE), n)
    assert np.array_equal(raw.packed[0], raw.packed[1])
    assert np.array_equal(raw.action[:, 0], raw.action[:, 1])
    assert raw.action[:, 0, :4].any()
    assert not np.array_equal(raw.physical[-1, :2], raw.physical[-1, 6:8])
    assert not raw.contacts.size
    u = np.repeat(raw.frames.reshape(-1, WIDTH*HEIGHT), 24, axis=0)
    measured = np.unpackbits(raw.packed[0], axis=1, bitorder="little")
    assert np.array_equal(measured[:, p.retina], u >= 128)
    assert np.array_equal(measured[:, len(p.retina)], np.arange(n) == 0)
    x = np.hstack((u, (np.arange(n) == 0)[:, None])).astype(np.float32)
    assert np.array_equal(x[0], currents(raw.frames[0], born=True)[0])
    playback = p.graph.compile().run(x)
    assert np.array_equal(playback.packed, raw.packed[0])


def test_pre_integration_witness_and_guarded_camera():
    from scripts.glass_witness import electrical, physics
    m = scene()
    a, b = visual(9064), visual(9403)
    cameras = [Camera(m)]*28
    life = live((a, b), cameras, Pair(m, CABLE), 24*28)
    repeat = live((a, b), cameras, Pair(m, CABLE), 24*28, order=(1, 0))
    for key in vars(life):
        assert getattr(life, key).tobytes() == getattr(repeat, key).tobytes()
    physics(life, m, CABLE, cameras)
    for j, p in enumerate((a, b)):
        electrical(life, p, j)
    life.frames[3, 2, 5] ^= 1
    with pytest.raises(ValueError, match="shared exposure"):
        physics(life, m, CABLE, cameras)
    bad = Camera(m)
    bad.expose = lambda d: np.ones((1, WIDTH), np.uint8)
    with pytest.raises(ValueError, match="wrong retinal frame"):
        live((a, b), [bad], Pair(m, CABLE), 24)
    with pytest.raises(ValueError, match="different camera"):
        live((a, b), [Camera(scene())], Pair(m, CABLE), 24)
    with pytest.raises(ValueError, match="unequal clocks"):
        live((a, b), iter(cameras[:1]), Pair(m, CABLE), 48)


def test_signed_zero_in_physical_witness():
    """The separate decoder must reproduce the sign bit of every inactive lead too."""
    from scripts.glass_plan import CABLES
    from scripts.glass_witness import physics
    from scripts.mirror_record import digest

    m = scene()
    cam = Camera(m)
    # No registered draws or recordings. Include a quiet interval and both wiring orders.
    n = 480
    wiring = np.zeros((n, 2), int)
    wiring[:n//2, 1] = 1
    wiring[n//2:, 0] = 1
    a, b = visual(9064), visual(9403)
    for cable in CABLES:
        cables = (cable, cable)
        cameras = [cam]*(n//24)
        z = live((a, b), cameras, Pair(m, cables), n, wiring=wiring)
        assert physics(z, m, cables, cameras, wiring=wiring) == digest(z.physical)
