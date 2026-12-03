"""Scene content for rgbd_synth.py: primitives, textures and the three scenes.

Python stdlib only, like the renderer. A scene is a static part (never changes, ray-cast
once per fixed camera and cached) and a dynamic part (rebuilt for every time t). All
scenes share one camera rig, defined in rgbd_synth.py, that looks at CENTER from 2.6 m
away; the scenes are built to fit it.

    room       8 x 8 x 3 m room with a few props; tumbling cube + 3 orbiting, pulsing balls
    mannequin  furnished living room; a ~1.4 m human figure walking a circle, waving
    street     scaled-down (about 1:5) street corner; cars on fixed lanes, one pedestrian
               on the crosswalk

Conventions: world z-up, metres, floor at z = 0.
"""
import math

INF = float("inf")
EPS = 1e-6
CENTER = (0.0, 0.0, 1.0)  # where every camera looks; the dynamic part moves around it
TAU = 2.0 * math.pi


# ----------------------------------------------------------------------------- math
def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a):
    s = 1.0 / math.sqrt(dot(a, a))
    return (a[0] * s, a[1] * s, a[2] * s)


def lerp(a, b, w):
    return (a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w)


def rot(axis, ang):
    """Rotation matrix (rows) for angle `ang` around `axis`, maps local -> world."""
    x, y, z = norm(axis)
    c, s = math.cos(ang), math.sin(ang)
    k = 1.0 - c
    return ((c + x * x * k, x * y * k - z * s, x * z * k + y * s),
            (y * x * k + z * s, c + y * y * k, y * z * k - x * s),
            (z * x * k - y * s, z * y * k + x * s, c + z * z * k))


def frame(ex, ey, ez):
    """Rotation matrix (rows) whose columns are the local axes ex, ey, ez in world."""
    return ((ex[0], ey[0], ez[0]), (ex[1], ey[1], ez[1]), (ex[2], ey[2], ez[2]))


def mat_vec(R, v):
    return (dot(R[0], v), dot(R[1], v), dot(R[2], v))


def mat_t_vec(R, v):
    return (R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2],
            R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2],
            R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2])


def hash01(i, j, k=0):
    """Deterministic pseudo-random value in [0, 1] for an integer cell."""
    h = (i * 73856093 ^ j * 19349663 ^ k * 83492791) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * 0x2C1B3C6D) & 0xFFFFFFFF
    return ((h ^ (h >> 12)) & 0xFFFF) / 65535.0


def smooth_window(t, t0, t1, ramp=0.3):
    """0 outside [t0, t1], 1 inside, with smooth ramps of `ramp` seconds."""
    if t <= t0 or t >= t1:
        return 0.0
    w = min((t - t0) / ramp, (t1 - t) / ramp, 1.0)
    return w * w * (3.0 - 2.0 * w)


# ----------------------------------------------------------------------------- textures
# signature: tex(p_world, q_local, n_local) -> albedo (r, g, b) in [0, 1]
WALL_COLOURS = ((0.80, 0.55, 0.50), (0.55, 0.70, 0.82), (0.60, 0.78, 0.55), (0.85, 0.80, 0.55))
CUBE_COLOURS = ((0.9, 0.2, 0.2), (0.2, 0.8, 0.8), (0.2, 0.8, 0.2),
                (0.8, 0.2, 0.8), (0.2, 0.3, 0.9), (0.9, 0.8, 0.2))
SPHERE_COLOURS = (((0.95, 0.35, 0.10), (0.95, 0.95, 0.90)),
                  ((0.10, 0.60, 0.95), (0.95, 0.95, 0.90)),
                  ((0.30, 0.85, 0.25), (0.15, 0.15, 0.20)))


def tex_room(p, q, n):
    x, y, z = p
    if n[2] > 0.5:  # floor: 0.5 m checker tiles with per-tile variation
        i, j = math.floor(x * 2.0), math.floor(y * 2.0)
        s = (0.75 if (i + j) & 1 else 0.5) * (0.85 + 0.15 * hash01(i, j))
        return (s, 0.85 * s, 0.65 * s)
    if n[2] < -0.5:  # ceiling
        return (0.85, 0.85, 0.82)
    if z < 0.12:  # skirting board
        return (0.25, 0.22, 0.20)
    w = (0 if n[0] > 0 else 1) if abs(n[0]) > 0.5 else (2 if n[1] > 0 else 3)
    u = y if abs(n[0]) > 0.5 else x
    s = 0.7 + 0.3 * hash01(math.floor(u * 4.0), math.floor(z * 4.0), w)  # 25 cm tiles
    c = WALL_COLOURS[w]
    return (c[0] * s, c[1] * s, c[2] * s)


def tex_checker(c1, c2, cell):
    def tex(p, q, n):  # 2D checker on each box face (constant axis skipped)
        k = sum(math.floor(qi / cell) for qi, ni in zip(q, n) if not ni)
        return c1 if k & 1 else c2
    return tex


def tex_cube(p, q, n):
    a = 0 if n[0] else (1 if n[1] else 2)
    c = CUBE_COLOURS[2 * a + (n[a] > 0)]
    k = sum(math.floor(qi * 8.0) for qi, ni in zip(q, n) if not ni)
    s = 1.0 if k & 1 else 0.6
    return (c[0] * s, c[1] * s, c[2] * s)


def tex_beachball(c1, c2):
    def tex(p, q, n):  # q = local unit direction
        lon = math.floor((math.atan2(q[1], q[0]) / math.pi + 1.0) * 4.0)  # 8 segments
        lat = math.floor((q[2] + 1.0) * 1.5)  # 3 bands
        return c1 if (lon + lat) & 1 else c2
    return tex


def tex_flat(c):
    def tex(p, q, n):
        return c
    return tex


def tex_head(skin, hair):
    """Sphere texture; local +x is the face direction."""
    def tex(p, q, n):
        if q[2] > 0.35 or q[0] < -0.25:  # hair on top and at the back
            return hair
        if q[0] > 0.8 and 0.05 < q[2] < 0.3 and 0.2 < abs(q[1]) < 0.45:  # eyes
            return (0.08, 0.08, 0.1)
        if q[0] > 0.85 and -0.45 < q[2] < -0.3 and abs(q[1]) < 0.25:  # mouth
            return (0.55, 0.2, 0.2)
        return skin
    return tex


def tex_rug(p, q, n):
    """Rug top: border, then concentric bands with a small checker."""
    x, y = q[0], q[1]
    edge = min(1.3 - abs(x), 0.9 - abs(y))
    if edge < 0.08:
        return (0.55, 0.12, 0.12)
    band = math.floor(edge / 0.12)
    k = (math.floor(x / 0.06) + math.floor(y / 0.06)) & 1
    base = ((0.75, 0.62, 0.35), (0.25, 0.35, 0.55))[band & 1]
    s = 1.0 if k else 0.8
    return (base[0] * s, base[1] * s, base[2] * s)


def tex_shelf(p, q, n):
    """Bookshelf: dark frame, rows of books with random colours and widths."""
    if n[0] < 0.5 and n[0] > -0.5:  # sides and top: plain wood
        return (0.40, 0.27, 0.15)
    row = math.floor((p[2]) / 0.36)
    zr = p[2] - row * 0.36
    if zr < 0.04:
        return (0.40, 0.27, 0.15)  # shelf board
    book = math.floor(p[1] / 0.05)
    h = hash01(book, row, 7)
    if zr > 0.18 + 0.14 * h:
        return (0.18, 0.12, 0.08)  # gap above a book
    return (0.3 + 0.6 * hash01(book, row, 1), 0.2 + 0.5 * hash01(book, row, 2),
            0.2 + 0.5 * hash01(book, row, 3))


def tex_street(p, q, n):
    """Enclosure of the street scene: asphalt floor with markings, sky walls/ceiling."""
    x, y, z = p
    if n[2] < -0.5:  # ceiling
        return (0.55, 0.72, 0.92)
    if n[2] < 0.5:  # walls: sky, lighter towards the horizon
        w = min(1.0, max(0.0, z / 3.0))
        return lerp((0.80, 0.87, 0.95), (0.45, 0.62, 0.90), w)
    on_x = abs(y) < STREET_RW  # on the road along x
    on_y = abs(x) < STREET_RW
    if not (on_x or on_y):
        return (0.5, 0.5, 0.5)  # covered by sidewalks anyway
    # crosswalks: across the x-road at x in [-1.15, -0.75], across the y-road at
    # y in [0.75, 1.15]; bars run along the road, alternating every 10 cm
    if on_x and -1.15 < x < -0.75 and math.floor(y / 0.1) & 1:
        return (0.92, 0.92, 0.88)
    if on_y and 0.75 < y < 1.15 and math.floor(x / 0.1) & 1:
        return (0.92, 0.92, 0.88)
    # dashed centre lines, not inside the crossing itself
    if on_x and not on_y and abs(y) < 0.015 and math.floor(x / 0.2) & 1:
        return (0.95, 0.85, 0.3)
    if on_y and not on_x and abs(x) < 0.015 and math.floor(y / 0.2) & 1:
        return (0.95, 0.85, 0.3)
    s = 0.24 + 0.08 * hash01(math.floor(x * 25.0), math.floor(y * 25.0), 5)
    return (s, s, s * 1.05)


def tex_facade(wall, frame_c=(0.25, 0.25, 0.28)):
    """Building block: window grid on the vertical faces, grey roof."""
    def tex(p, q, n):
        if n[2] > 0.5:
            return (0.35, 0.33, 0.32)
        z = p[2]
        u = p[1] if abs(n[0]) > 0.5 else p[0]
        cu, cz = math.floor(u / 0.3), math.floor(z / 0.35)
        fu, fz = u / 0.3 - cu, z / 0.35 - cz
        if z > 0.3 and 0.25 < fu < 0.75 and 0.3 < fz < 0.8:
            h = hash01(cu, cz, 11)
            if h > 0.8:
                return (0.95, 0.85, 0.5)  # lit window
            return (0.15 + 0.15 * h, 0.2 + 0.15 * h, 0.3 + 0.2 * h)
        if z <= 0.3 and 0.2 < fu < 0.8:
            return frame_c  # ground-floor band
        s = 0.9 + 0.1 * hash01(cu, cz, 3)
        return (wall[0] * s, wall[1] * s, wall[2] * s)
    return tex


def tex_car(colour):
    def tex(p, q, n):
        k = sum(math.floor(qi / 0.08) for qi, ni in zip(q, n) if not ni) & 1
        s = 1.0 if k else 0.85
        return (colour[0] * s, colour[1] * s, colour[2] * s)
    return tex


def tex_cabin(colour):
    def tex(p, q, n):  # roof in car colour, sides glass with a frame
        if n[2] > 0.5:
            return colour
        if any(abs(qi) < 0.03 for qi, ni in zip(q, n) if not ni):
            return (0.12, 0.12, 0.14)
        return (0.25, 0.32, 0.40)
    return tex


# ----------------------------------------------------------------------------- primitives
class Box:
    """Box with half extents `half`, rotation R (local->world rows, None = axis aligned).
    inside=True: the viewer is inside (room) -> far side is hit, normals point inward."""

    def __init__(self, center, half, tex, R=None, inside=False):
        self.c, self.h, self.tex, self.R, self.inside = center, half, tex, R, inside

    def bounds(self):
        if self.R is None:
            e = self.h
        else:
            e = tuple(sum(abs(self.R[i][j]) * self.h[j] for j in range(3)) for i in range(3))
        return sub(self.c, e), add(self.c, e)

    def hit(self, o, d):
        q = sub(o, self.c)
        if self.R is not None:
            q, d = mat_t_vec(self.R, q), mat_t_vec(self.R, d)
        tn, tf = -INF, INF
        for qi, di, hi in zip(q, d, self.h):
            if di == 0.0:
                if abs(qi) > hi:
                    return INF
                continue
            t1, t2 = (-hi - qi) / di, (hi - qi) / di
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tn:
                tn = t1
            if t2 < tf:
                tf = t2
        if tn > tf:
            return INF
        t = tf if self.inside else tn
        return t if t > EPS else INF

    def surface(self, p):
        q = sub(p, self.c)
        if self.R is not None:
            q = mat_t_vec(self.R, q)
        a = max((0, 1, 2), key=lambda i: abs(q[i]) / self.h[i])
        nl = [0.0, 0.0, 0.0]
        nl[a] = (1.0 if q[a] > 0.0 else -1.0) * (-1.0 if self.inside else 1.0)
        nl = tuple(nl)
        n = nl if self.R is None else mat_vec(self.R, nl)
        return n, self.tex(p, q, nl)


class Sphere:
    def __init__(self, center, radius, tex, R=None):
        self.c, self.r, self.tex, self.R = center, radius, tex, R

    def bounds(self):
        e = (self.r, self.r, self.r)
        return sub(self.c, e), add(self.c, e)

    def hit(self, o, d):
        ox, oy, oz = o[0] - self.c[0], o[1] - self.c[1], o[2] - self.c[2]
        a = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        b = ox * d[0] + oy * d[1] + oz * d[2]
        disc = b * b - a * (ox * ox + oy * oy + oz * oz - self.r * self.r)
        if disc < 0.0:
            return INF
        s = math.sqrt(disc)
        t = (-b - s) / a
        if t > EPS:
            return t
        t = (-b + s) / a
        return t if t > EPS else INF

    def surface(self, p):
        n = ((p[0] - self.c[0]) / self.r, (p[1] - self.c[1]) / self.r, (p[2] - self.c[2]) / self.r)
        nl = n if self.R is None else mat_t_vec(self.R, n)
        return n, self.tex(p, nl, nl)


def limb(a, b, width, depth, tex, fwd):
    """Box spanning joint a to joint b. Local z runs along the limb, local x is as close
    to `fwd` as possible, so the checker texture follows the body."""
    d = sub(b, a)
    length = math.sqrt(dot(d, d))
    ez = scale(d, 1.0 / length)
    ex = sub(fwd, scale(ez, dot(fwd, ez)))
    if dot(ex, ex) < 1e-8:
        ex = cross((0.0, 1.0, 0.0), ez)
    ex = norm(ex)
    ey = cross(ez, ex)
    return Box(lerp(a, b, 0.5), (depth / 2.0, width / 2.0, length / 2.0), tex,
               R=frame(ex, ey, ez))


def oriented_box(center, half, fwd, tex):
    """Box whose local x points along the horizontal direction `fwd`."""
    up = (0.0, 0.0, 1.0)
    left = cross(up, fwd)
    return Box(center, half, tex, R=frame(fwd, left, up))


# ----------------------------------------------------------------------------- room
def room_static():
    """Room + props. Never changes over time."""
    wood = tex_checker((0.55, 0.38, 0.22), (0.42, 0.28, 0.15), 0.2)
    return [
        Box((0.0, 0.0, 1.5), (4.0, 4.0, 1.5), tex_room, inside=True),  # room 8 x 8 x 3 m
        Box((2.9, 2.9, 0.4), (0.4, 0.4, 0.4), wood, R=rot((0, 0, 1), math.radians(20))),  # crate
        Box((-3.5, 1.2, 0.9), (0.3, 0.8, 0.9),
            tex_checker((0.30, 0.35, 0.50), (0.50, 0.55, 0.70), 0.3)),  # cabinet
        Box((2.7, -2.6, 0.3), (0.6, 0.4, 0.3),
            tex_checker((0.70, 0.70, 0.70), (0.35, 0.35, 0.40), 0.15)),  # bench
        Sphere((-2.6, -2.9, 0.5), 0.5, tex_beachball((0.9, 0.75, 0.1), (0.2, 0.2, 0.25))),  # ball
    ]


def room_dynamic(t):
    """The animated centre object at time t [s]: rigid motion plus non-rigid parts."""
    cx, cy, cz = CENTER
    prims: list = [Box((cx, cy, cz + 0.1 * math.sin(TAU * 0.5 * t)), (0.25, 0.25, 0.25), tex_cube,
                 R=rot((0.3, 0.2, 1.0), TAU * 0.25 * t))]
    for k, (c1, c2) in enumerate(SPHERE_COLOURS):
        ph = TAU * k / 3.0
        ang = TAU * 0.4 * t + ph
        rad = 0.7 + 0.08 * math.sin(TAU * 0.7 * t + ph)
        pos = (cx + rad * math.cos(ang), cy + rad * math.sin(ang),
               cz + 0.25 * math.sin(TAU * 0.3 * t + 2.0 * ph))
        r = 0.12 + 0.03 * math.sin(TAU * 1.1 * t + ph)  # pulsating radius
        prims.append(Sphere(pos, r, tex_beachball(c1, c2), R=rot((0, 0, 1), TAU * 0.8 * t + ph)))
    return prims


# ----------------------------------------------------------------------------- mannequin
SKIN = ((0.86, 0.68, 0.55), (0.80, 0.62, 0.50))
TEX_SHIRT = tex_checker((0.20, 0.45, 0.75), (0.85, 0.85, 0.80), 0.06)
TEX_TROUSERS = tex_checker((0.22, 0.22, 0.30), (0.35, 0.33, 0.28), 0.05)
TEX_SKIN = tex_checker(SKIN[0], SKIN[1], 0.04)
TEX_SHOE = tex_flat((0.12, 0.10, 0.09))
TEX_HEAD = tex_head(SKIN[0], (0.25, 0.16, 0.10))


def mannequin(base, heading, phase, t, size=1.0, wave=0.0, turn=0.0, shirt=TEX_SHIRT):
    """A human figure built from boxes and spheres, posed by forward kinematics.

    base     ground point under the pelvis (x, y, z)
    heading  walking direction, radians around z
    phase    gait phase in radians (one full cycle = two steps); constant = standing
    size     1.0 is ~1.71 m tall
    wave     0..1, how far the right arm is raised into a wave
    turn     head yaw relative to the body, radians

    Proportions are those of an adult; every length below is in metres at size 1.
    """
    S = size
    f = (math.cos(heading), math.sin(heading), 0.0)
    l = (-f[1], f[0], 0.0)
    up = (0.0, 0.0, 1.0)

    def at(fw, lt, z):
        return (base[0] + (f[0] * fw + l[0] * lt) * S,
                base[1] + (f[1] * fw + l[1] * lt) * S,
                base[2] + z * S)

    def direction(fw, lt, z):  # unit vector from body-frame components
        return norm((f[0] * fw + l[0] * lt, f[1] * fw + l[1] * lt, z))

    swing = 0.45 * math.sin(phase)
    bob = 0.015 * (1.0 - math.cos(2.0 * phase)) / 2.0
    hip_z = 0.92 + bob
    prims: list = []

    # pelvis, torso, neck, head
    prims.append(oriented_box(at(0.0, 0.0, hip_z + 0.04), (0.10 * S, 0.15 * S, 0.08 * S),
                              f, TEX_TROUSERS))
    prims.append(oriented_box(at(0.0, 0.0, hip_z + 0.33), (0.11 * S, 0.18 * S, 0.22 * S),
                              f, shirt))
    prims.append(oriented_box(at(0.0, 0.0, hip_z + 0.59), (0.04 * S, 0.04 * S, 0.05 * S),
                              f, TEX_SKIN))
    prims.append(Sphere(at(0.01, 0.0, hip_z + 0.72), 0.11 * S, TEX_HEAD,
                        R=rot(up, heading + turn)))

    # legs: thigh angle swings around the hip, the knee bends while the leg swings forward
    for side, sgn in ((1.0, 1.0), (-1.0, -1.0)):
        th = sgn * swing
        knee = 0.1 + 0.55 * max(0.0, sgn * math.cos(phase))
        hip = at(0.0, 0.09 * side, hip_z)
        kn = add(hip, scale(direction(math.sin(th), 0.0, -math.cos(th)), 0.44 * S))
        an = add(kn, scale(direction(math.sin(th - knee), 0.0, -math.cos(th - knee)), 0.43 * S))
        prims.append(limb(hip, kn, 0.13 * S, 0.14 * S, TEX_TROUSERS, f))
        prims.append(limb(kn, an, 0.10 * S, 0.11 * S, TEX_TROUSERS, f))
        foot_c = add(an, add(scale(f, 0.06 * S), (0.0, 0.0, -0.02 * S)))
        prims.append(oriented_box(foot_c, (0.12 * S, 0.045 * S, 0.03 * S), f, TEX_SHOE))

    # arms: swing opposite to the legs; the right arm can blend into a wave
    for side, sgn in ((1.0, -1.0), (-1.0, 1.0)):
        a = sgn * 0.35 * math.sin(phase)
        sh = at(0.0, 0.21 * side, hip_z + 0.50)
        upper = direction(math.sin(a), 0.08 * side, -math.cos(a))
        fore = direction(math.sin(a + 0.3), 0.04 * side, -math.cos(a + 0.3))
        if side < 0 and wave > 0.0:
            g = 0.5 * math.sin(TAU * 2.0 * t)  # forearm waving side to side
            upper = norm(lerp(upper, direction(0.15, 0.6 * side, 0.8), wave))
            fore = norm(lerp(fore, direction(0.1, side * math.sin(g), math.cos(g)), wave))
        el = add(sh, scale(upper, 0.29 * S))
        wr = add(el, scale(fore, 0.27 * S))
        prims.append(limb(sh, el, 0.09 * S, 0.09 * S, shirt, f))
        prims.append(limb(el, wr, 0.075 * S, 0.075 * S, TEX_SKIN, f))
        prims.append(Sphere(add(wr, scale(fore, 0.04 * S)), 0.045 * S, TEX_SKIN))
    return prims


def living_static():
    """The room shell, furnished. Furniture stays beyond the camera ring (r > 2.6 m) so no
    camera sits inside or right behind it, and in the directions the training cameras
    look (azimuth 60, 180, 300), so it appears behind the walking figure."""
    wood = tex_checker((0.55, 0.38, 0.22), (0.42, 0.28, 0.15), 0.2)
    dark_wood = tex_checker((0.35, 0.23, 0.13), (0.28, 0.18, 0.10), 0.1)
    fabric = tex_checker((0.45, 0.55, 0.40), (0.38, 0.47, 0.33), 0.12)
    prims: list = [
        Box((0.0, 0.0, 1.5), (4.0, 4.0, 1.5), tex_room, inside=True),
        Box((0.0, 0.0, 0.006), (1.3, 0.9, 0.006), tex_rug),  # rug under the walk
        # dining table at azimuth 60, with two chairs
        Box((1.6, 2.9, 0.72), (0.6, 0.4, 0.03), wood),
    ]
    for dx in (-0.53, 0.53):
        for dy in (-0.33, 0.33):
            prims.append(Box((1.6 + dx, 2.9 + dy, 0.345), (0.03, 0.03, 0.345), dark_wood))
    for cx in (0.75, 2.45):
        prims += [
            Box((cx, 2.9, 0.45), (0.2, 0.2, 0.025), dark_wood),  # seat
            Box((cx + (0.18 if cx > 1.6 else -0.18), 2.9, 0.72), (0.02, 0.2, 0.25), dark_wood),
            Box((cx, 2.9, 0.21), (0.03, 0.03, 0.21), dark_wood),  # pedestal
        ]
    prims += [
        # bookshelf against the wall at azimuth 180
        Box((-3.75, 0.0, 0.9), (0.22, 0.9, 0.9), tex_shelf),
        # sofa against the wall at azimuth ~300
        Box((1.6, -3.45, 0.22), (0.9, 0.4, 0.22), fabric),
        Box((1.6, -3.85, 0.55), (0.9, 0.1, 0.45), fabric),
        Box((0.62, -3.5, 0.32), (0.08, 0.45, 0.32), fabric),
        Box((2.58, -3.5, 0.32), (0.08, 0.45, 0.32), fabric),
        # floor lamp and a potted plant
        Box((-3.2, -3.2, 0.75), (0.02, 0.02, 0.75), tex_flat((0.2, 0.2, 0.22))),
        Sphere((-3.2, -3.2, 1.6), 0.18, tex_beachball((0.95, 0.9, 0.75), (0.85, 0.8, 0.65))),
        Box((-3.0, 2.6, 0.2), (0.15, 0.15, 0.2), tex_checker((0.7, 0.4, 0.25), (0.6, 0.33, 0.2), 0.1)),
        Sphere((-3.0, 2.6, 0.65), 0.3, tex_beachball((0.2, 0.55, 0.2), (0.15, 0.4, 0.15))),
    ]
    return prims


WALK_RADIUS = 0.7   # m; the cameras show only ~1.26 m of height at 1.6 m distance
WALK_SPEED = 0.6    # m/s
FIGURE_SIZE = 0.8   # ~1.37 m tall


def living_dynamic(t):
    ang = WALK_SPEED / WALK_RADIUS * t
    base = (CENTER[0] + WALK_RADIUS * math.cos(ang), CENTER[1] + WALK_RADIUS * math.sin(ang), 0.0)
    heading = ang + math.pi / 2.0  # counter-clockwise tangent
    phase = TAU * WALK_SPEED * t / (1.1 * FIGURE_SIZE)  # ~1.1 m per gait cycle at size 1
    wave = max(smooth_window(t, 2.5, 4.0), smooth_window(t, 6.0, 7.2))
    turn = 0.35 * math.sin(TAU * 0.25 * t)
    return mannequin(base, heading, phase, t, size=FIGURE_SIZE, wave=wave, turn=turn)


# ----------------------------------------------------------------------------- street
STREET_RW = 0.7      # road half width; two lanes at +-0.35
SIDEWALK_H = 0.05


def street_static():
    """Street corner at about 1:5: two roads crossing at the centre, raised sidewalks in
    the four quadrants, L-shaped building blocks set back beyond the camera ring
    (|x| or |y| >= 3 m), lamp posts, a bench, a bin and two trees."""
    rw, top = STREET_RW, SIDEWALK_H
    paving = tex_checker((0.68, 0.66, 0.62), (0.60, 0.58, 0.55), 0.15)
    walls = (((0.75, 0.55, 0.45), 2.4), ((0.70, 0.70, 0.62), 1.8),
             ((0.55, 0.60, 0.70), 2.6), ((0.80, 0.72, 0.50), 2.0))
    prims: list = [Box((0.0, 0.0, 1.5), (4.0, 4.0, 1.5), tex_street, inside=True)]
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        prims.append(Box((sx * (rw + 4.0) / 2.0, sy * (rw + 4.0) / 2.0, top / 2.0),
                         ((4.0 - rw) / 2.0, (4.0 - rw) / 2.0, top / 2.0), paving))
        colour, h = walls[k]
        tex = tex_facade(colour)
        x0 = rw + 0.2
        prims.append(Box((sx * (x0 + 4.0) / 2.0, sy * 3.5, h / 2.0),
                         ((4.0 - x0) / 2.0, 0.5, h / 2.0), tex))
        prims.append(Box((sx * 3.5, sy * (x0 + 3.0) / 2.0, h / 2.0),
                         (0.5, (3.0 - x0) / 2.0, h / 2.0), tex))
    pole = tex_flat((0.18, 0.2, 0.2))
    lamp = tex_flat((0.98, 0.95, 0.8))
    for x, y in ((0.85, 0.85), (0.85, -0.85), (-1.35, 1.0)):
        prims.append(Box((x, y, top + 0.45), (0.015, 0.015, 0.45), pole))
        prims.append(Sphere((x, y, top + 0.93), 0.04, lamp))
    prims += [
        Box((-1.6, 1.3, top + 0.06), (0.2, 0.06, 0.015),
            tex_checker((0.5, 0.35, 0.2), (0.4, 0.28, 0.16), 0.05)),  # bench seat
        Box((-1.6, 1.37, top + 0.11), (0.2, 0.012, 0.05), tex_flat((0.45, 0.3, 0.18))),
        Box((-1.6, 1.3, top + 0.025), (0.18, 0.04, 0.025), pole),
        Box((1.4, -1.5, top + 0.07), (0.05, 0.05, 0.07), tex_flat((0.15, 0.35, 0.2))),  # bin
    ]
    for x, y in ((2.0, -2.0), (-2.0, -1.2)):
        prims.append(Box((x, y, top + 0.3), (0.03, 0.03, 0.3), tex_flat((0.35, 0.25, 0.15))))
        prims.append(Sphere((x, y, top + 0.75), 0.25,
                            tex_beachball((0.25, 0.55, 0.2), (0.18, 0.42, 0.15))))
    return prims


# (axis, direction, lane offset [m], speed [m/s], time at the enclosure edge [s], colour)
# Schedules are staggered so no two cars are in the crossing at once, and the pedestrian
# is off the lane each car uses when it passes the crosswalk.
CARS = (
    ("y", -1, -0.35, 2.2, -1.0, (0.85, 0.15, 0.12)),
    ("x", +1, -0.35, 2.0, 0.0, (0.15, 0.35, 0.80)),
    ("y", +1, +0.35, 1.8, 2.0, (0.95, 0.80, 0.15)),
    ("x", -1, +0.35, 2.4, 4.0, (0.85, 0.85, 0.85)),
)
CAR_EDGE = 4.6  # cars enter/leave this far from the centre, behind the enclosure wall
PEDESTRIAN = {"x": -0.95, "y0": -1.1, "start": 0.8, "speed": 0.35, "size": 0.2}


def car(pos, fwd, travelled, colour):
    """Body, cabin and four wheels; wheels are textured spheres that spin with distance."""
    up = (0.0, 0.0, 1.0)
    left = cross(up, fwd)
    prims: list = [
        oriented_box(add(pos, (0.0, 0.0, 0.13)), (0.45, 0.18, 0.07), fwd, tex_car(colour)),
        oriented_box(add(pos, add(scale(fwd, -0.05), (0.0, 0.0, 0.26))), (0.25, 0.16, 0.06),
                     fwd, tex_cabin(colour)),
    ]
    r = 0.06
    spin = rot(left, travelled / r)
    wheel = tex_beachball((0.08, 0.08, 0.08), (0.45, 0.45, 0.45))
    for a in (-0.3, 0.3):
        for b in (-0.17, 0.17):
            c = add(pos, add(scale(fwd, a), add(scale(left, b), (0.0, 0.0, r))))
            prims.append(Sphere(c, r, wheel, R=spin))
    return prims


def street_dynamic(t):
    prims: list = []
    for axis, sgn, lane, v, t0, colour in CARS:
        travelled = v * (t - t0)
        s = -sgn * CAR_EDGE + sgn * travelled
        if travelled < 0.0 or abs(s) > CAR_EDGE:
            continue
        if axis == "x":
            pos, fwd = (s, lane, 0.0), (float(sgn), 0.0, 0.0)
        else:
            pos, fwd = (lane, s, 0.0), (0.0, float(sgn), 0.0)
        prims += car(pos, fwd, travelled, colour)

    p = PEDESTRIAN
    walked = p["speed"] * max(0.0, t - p["start"])
    y = p["y0"] + walked
    z = SIDEWALK_H if abs(y) > STREET_RW else 0.0
    phase = TAU * walked / (1.1 * p["size"])
    prims += mannequin((p["x"], y, z), math.pi / 2.0, phase, t, size=p["size"],
                       shirt=tex_checker((0.85, 0.3, 0.2), (0.9, 0.85, 0.75), 0.015))
    return prims


# ----------------------------------------------------------------------------- registry
class Scene:
    def __init__(self, static, dynamic, light):
        self.static, self.dynamic, self.light = static, dynamic, light


SCENES = {
    "room": Scene(room_static, room_dynamic, (0.6, -0.8, 2.8)),
    "mannequin": Scene(living_static, living_dynamic, (0.6, -0.8, 2.8)),
    "street": Scene(street_static, street_dynamic, (1.0, -1.0, 2.9)),
}
