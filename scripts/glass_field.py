"""Line-of-sight checks after recording. Only used by offline mechanical observers."""
from copy import copy

import numpy as np

from src.indicator_body import check
from src.looking_glass import _rays


class Visibility:
    """Separately intersect both opaque objects to detect overlap on exactly the native rays."""
    def __init__(self, camera):
        self.camera = camera
        m = camera.model
        base = m.geom_group.copy()
        self.model = view = copy(m)
        check(not np.shares_memory(view.geom_group, m.geom_group) and
              not (base == 5).any(), "optical diagnostic must be isolated")
        self.body = np.full(m.ngeom, -1, int)
        for k, body_id in enumerate(m.geom_bodyid):
            name = m.body(int(body_id)).name
            for j in (0, 1):
                if name.startswith(f"arm{j}_"):
                    self.body[k] = j
                    if base[k] == 2:
                        view.geom_group[k] = 2+3*j
        check(np.array_equal(m.geom_group, base) and
              (view.geom_group == 2).sum() == (view.geom_group == 5).sum() == 13,
              "unexpected ray grouping")
        self.groups = (np.array([0, 0, 1, 0, 0, 0], np.uint8),
                       np.array([0, 0, 0, 0, 0, 1], np.uint8))

    def measure(self, d):
        c = self.camera
        hits = []
        for j, group in enumerate(self.groups):
            objects, distances, _ = _rays(self.model, d, c.virtual, c.reflection, group)
            which = objects >= 0
            check((self.body[objects[which]] == j).all() and
                  (distances[which] > c.depth[which]).all(), "unexpected surface")
            hits.append(which.reshape(c.size))
        a, b = hits
        union = a | b
        boundary = union.copy()
        boundary[1:-1, 1:-1] = False
        return (int(a.sum()), int(b.sum()), int((a & b).sum()), int(boundary.sum()))

    def independent(self, ids):
        return set(self.body[ids]) != {0, 1}
