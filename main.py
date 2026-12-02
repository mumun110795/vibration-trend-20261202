"""Candidate 10: iterative gap-split active detection; anchored linear+quadratic rise
models; step model; spike model; smoothed walk-back onset refinement. Pure stdlib."""
import json, math, os
from statistics import median

P = dict(
    gap_min=0.40,
    d_min=0.13, z_min=2.6,
    rise_gain_min=0.30,
    spike_h_min=0.30,
)

def _med(a): return median(a) if a else 0.0

def _active(t, y):
    t, y = list(t), list(y)
    for _ in range(1):
        n = len(y)
        if n < 10: break
        s = sorted(y)
        lo = max(1, n // 20); hi = min(n - 2, (19 * n) // 20)
        best_g, best_i = 0.0, -1
        for i in range(lo, hi + 1):
            g = s[i + 1] - s[i]
            if g > best_g: best_g, best_i = g, i
        spread = s[best_i] - s[max(0, best_i - max(3, (best_i + 1) // 3))] if best_i >= 0 else 9.9
        if best_i >= 0 and best_i + 1 >= 3 and n - best_i - 1 >= 4 and (best_g > 1.1 or (best_g > P['gap_min'] and spread < 0.8)):
            cut = (s[best_i] + s[best_i + 1]) / 2
            pairs = [(a, b) for a, b in zip(t, y) if b > cut]
            if len(pairs) >= 4:
                kt = [p[0] for p in pairs]
                # step-guard: if the kept part could be a confirmed change's post group
                # (>=7 readings spanning >=14d) and every removed reading precedes every
                # kept reading in time, this is a level step, not a floor: do not split.
                removed_t = [a for a, b in zip(t, y) if b <= cut]
                step_like = len(pairs) >= 7 and (kt[-1] - kt[0]) >= 14 and removed_t and max(removed_t) < min(kt)
                if not step_like:
                    t, y = kt, [p[1] for p in pairs]
                    continue
        break
    return t, y

def _prefix(t, y):
    pt = [0.0]; py = [0.0]; pyy = [0.0]; pty = [0.0]; ptt = [0.0]; pttt = [0.0]; ptttt = [0.0]; ptty = [0.0]
    for i in range(len(y)):
        ti = t[i]
        pt.append(pt[-1] + ti); py.append(py[-1] + y[i]); pyy.append(pyy[-1] + y[i] * y[i])
        pty.append(pty[-1] + ti * y[i]); ptt.append(ptt[-1] + ti * ti)
        pttt.append(pttt[-1] + ti ** 3); ptttt.append(ptttt[-1] + ti ** 4); ptty.append(ptty[-1] + ti * ti * y[i])
    return pt, py, pyy, pty, ptt, pttt, ptttt, ptty

def _const_loss(PX, a, b):
    n = b - a
    if n <= 0: return 0.0
    sy = PX[1][b] - PX[1][a]; syy = PX[2][b] - PX[2][a]
    return max(syy - sy * sy / n, 0.0)

def _anchored(PX, ta, k, power):
    """Model: pre = pre mean; post = base + s*(t-ta[k])**power, s>=0. Returns (loss, s, base)."""
    pt, py, pyy, pty, ptt, pttt, ptttt, ptty = PX
    N = len(ta)
    if k <= 0 or k >= N: return None
    base = (py[k] - py[0]) / k
    pre_loss = max((pyy[k] - pyy[0]) - base * (py[k] - py[0]), 0.0)
    tau = ta[k]; m = N - k
    S = [0.0] * 5; Sy = py[N] - py[k]; Syy = pyy[N] - pyy[k]
    st = pt[N] - pt[k]; stt = ptt[N] - ptt[k]; sttt = pttt[N] - pttt[k]; stttt = ptttt[N] - ptttt[k]
    sty = pty[N] - pty[k]; stty = ptty[N] - ptty[k]
    if power == 1:
        sw = st - m * tau
        sww = stt - 2 * tau * st + m * tau * tau
        swy = (sty - tau * Sy) - base * sw
    else:
        sw = stt - 2 * tau * st + m * tau * tau
        sww = stttt - 4 * tau * sttt + 6 * tau * tau * stt - 4 * tau ** 3 * st + m * tau ** 4
        swy = (stty - 2 * tau * sty + tau * tau * Sy) - base * sw
    syy_b = Syy - 2 * base * Sy + m * base * base
    if sww <= 0: return pre_loss + max(syy_b, 0.0), 0.0, base
    s = swy / sww
    if s < 0: s = 0.0
    post = syy_b - s * swy if s > 0 else syy_b
    return pre_loss + max(post, 0.0), s, base

def _anchored_sqrt(ta, yc, k):
    """Model: pre = pre mean; post = base + s*sqrt(t - ta[k]). Direct O(n). Returns (loss, s, base)."""
    N = len(ta)
    if k <= 0 or k >= N: return None
    base = sum(yc[:k]) / k
    tau = ta[k]
    sw = sww = swy = syy_b = 0.0
    loss = 0.0
    for i in range(k):
        d = yc[i] - base; loss += d * d
    for i in range(k, N):
        w = math.sqrt(max(ta[i] - tau, 0.0))
        d = yc[i] - base
        sw += w; sww += w * w; swy += w * d; syy_b += d * d
    if sww <= 0: return loss + syy_b, 0.0, base
    s = swy / sww
    if s < 0: s = 0.0
    return loss + (syy_b - s * swy if s > 0 else syy_b), s, base

def _line_loss_post(PX, a, b):
    pt, py, pyy, pty, ptt = PX[0], PX[1], PX[2], PX[3], PX[4]
    n = b - a
    st = pt[b] - pt[a]; sy = py[b] - py[a]; stt = ptt[b] - ptt[a]; sty = pty[b] - pty[a]; syy = pyy[b] - pyy[a]
    den = n * stt - st * st
    if den <= 0: return _const_loss(PX, a, b), 0.0
    slope = (n * sty - st * sy) / den
    inter = (sy - slope * st) / n
    loss = syy - 2 * inter * sy - 2 * slope * sty + n * inter * inter + 2 * inter * slope * st + slope * slope * stt
    return max(loss, 0.0), slope

def _smooth(ya, w=5):
    n = len(ya)
    return [_med(ya[max(0, i - w // 2):min(n, i + w // 2 + 1)]) for i in range(n)]

def classify(timestamps, values, P=P):
    t = [float(x) for x in timestamps]
    y = [math.log(max(x, 1e-12)) for x in values]
    ta, ya = _active(t, y)
    n = len(ya)
    if n < 15: return "insufficient_data", None
    if ta[-1] - ta[0] < 14: return "insufficient_data", None
    if n > 6000:
        stride = (n + 5999) // 6000
        ta, ya = ta[::stride], ya[::stride]
        n = len(ya)
    dif = [abs(ya[i + 1] - ya[i]) for i in range(n - 1)]
    sig = max(_med(dif) / 0.954 if dif else 0.05, 0.02)
    gm = _med(ya)
    yc = [min(max(v, gm - 1.2), gm + 1.2) for v in ya]
    PX = _prefix(ta, yc)
    scan = 1 if n <= 2500 else max(1, n // 2500)
    loss0 = _const_loss(PX, 0, n)
    pen = 3.0 * sig * sig * max(10.0, 3 * math.log(n))
    bs = None
    for k in range(4, n - 3, scan):
        l = _const_loss(PX, 0, k) + _const_loss(PX, k, n)
        if bs is None or l < bs[0]: bs = (l, k)
    br = None  # (loss, k, power, s, base)
    for k in range(4, n - 5, scan):
        for power in (1, 2):
            r = _anchored(PX, ta, k, power)
            if r is None: continue
            if br is None or r[0] < br[0]: br = (r[0], k, power, r[1], r[2])
    # anchored sqrt (decelerating rise): candidate breakpoints only, O(n) each
    cand_k = set()
    if bs is not None: cand_k.update(range(max(4, bs[1] - 6), min(n - 5, bs[1] + 7)))
    if br is not None: cand_k.update(range(max(4, br[1] - 6), min(n - 5, br[1] + 7)))
    cand_k.update(range(4, n - 5, max(1, n // 60)))
    for k in sorted(cand_k):
        r = _anchored_sqrt(ta, yc, k)
        if r is None: continue
        if br is None or r[0] < br[0]: br = (r[0], k, 0.5, r[1], r[2])
    spike = _spike_model(ta, ya, sig, PX)
    def tail_c(k):
        if k is None or k <= 0: return False
        onset = (ta[k - 1] + ta[k]) / 2
        if not ((n - k) <= 5 and (ta[-1] - onset) < 7): return False
        # pre segment must itself be flat (no earlier change): its best split gain < pen
        if k >= 10:
            base_pre = _const_loss(PX, 0, k)
            g = 0.0
            for kk in range(4, k - 3, scan):
                g = max(g, base_pre - _const_loss(PX, 0, kk) - _const_loss(PX, kk, k))
            if g > pen: return False
        return True
    if spike is not None:
        a, b, h, loss_sp = spike
        ok_geom = a >= 6 and ta[a - 1] - ta[0] >= 10 and (n - a) >= 7 and (ta[-1] - ta[a]) >= 14
        if ok_geom and loss_sp + pen < loss0 and loss_sp <= min(bs[0], br[0]) + pen:
            if tail_c(a): return "insufficient_data", None
            return "spike_recovery", (ta[a - 1] + ta[a]) / 2
    step_ok = False; d_step = 0.0
    if bs is not None:
        d_step = _med(ya[bs[1]:]) - _med(ya[:bs[1]])
        step_ok = d_step > max(P['d_min'], P['z_min'] * sig) and bs[0] + pen < loss0
    rise_ok = False; gain_rise = 0.0
    if br is not None:
        gain_rise = br[3] * (ta[-1] - ta[br[1]]) ** br[2] if br[2] != 0.5 else br[3] * math.sqrt(ta[-1] - ta[br[1]])
        rise_ok = br[3] > 0 and gain_rise > max(P['rise_gain_min'], 3 * sig) and br[0] + pen < loss0
    if not step_ok and not rise_ok: return "no_change", None
    choose_rise = False
    if rise_ok and step_ok:
        if br[0] + pen < bs[0]: choose_rise = True
        else:
            ll, slope = _line_loss_post(PX, bs[1], n)
            cl = _const_loss(PX, bs[1], n)
            if slope > 0 and ll < 0.65 * cl and slope * (ta[-1] - ta[bs[1]]) > max(0.25, 2.5 * sig):
                choose_rise = True
    elif rise_ok: choose_rise = True
    sm = _smooth(ya)
    if choose_rise:
        k = br[1]; base = br[4]
        if tail_c(k): return "insufficient_data", None
        # walk back on smoothed curve to first sustained crossing of base + h0.
        # The threshold level is the LOCAL pre-breakpoint level (median of the
        # smoothed series over the last third of the pre segment), floored at the
        # fitted global base: a baseline that itself stepped up shortly before
        # the rise must not drag the onset back to the earlier level (dev-1),
        # while on a flat baseline the local level equals the global one.
        h0 = max(0.05, 1.0 * sig)
        w = max(6, k // 3)
        base_wb = _med(sm[max(0, k - w):k])
        if base_wb < base: base_wb = base
        j = k
        while j > 0 and sm[j - 1] > base_wb + h0: j -= 1
        onset = (ta[j - 1] + ta[j]) / 2 if j > 0 else ta[0]
        # never walk back more than 15 days before the fitted breakpoint
        onset = max(onset, ta[k] - 15.0)
        return "sustained_rise", onset
    k = bs[1]
    if tail_c(k): return "insufficient_data", None
    base = _med(ya[:k])
    # onset walk-back threshold from the LOCAL pre-step level (median over the
    # last third of the pre segment), floored at the global pre median: with a
    # two-level baseline the global median sits between the levels and the
    # walk-back overshoots into the earlier level; on a flat baseline the local
    # level equals the global one, so nothing changes there.
    w = max(6, k // 3)
    base_wb = _med(ya[max(0, k - w):k])
    if base_wb < base: base_wb = base
    j = k
    while j > 0 and ya[j - 1] > base_wb + 0.25 * d_step: j -= 1
    return "step_stable", (ta[j - 1] + ta[j]) / 2 if j > 0 else ta[0]

def _spike_model(ta, ya, sig, PX):
    n = len(ya)
    if n < 14: return None
    sm = _smooth(ya)
    base = _med(ya[:max(4, n // 3)])
    pk = max(range(n), key=lambda i: sm[i])
    h = sm[pk] - base
    if h < max(P['spike_h_min'], 3.2 * sig): return None
    thr = base + 0.5 * h
    a = pk
    while a > 0 and sm[a - 1] > thr: a -= 1
    b = pk
    while b < n - 1 and sm[b + 1] > thr: b += 1
    if b - a + 1 < 3 or ta[b] - ta[a] < 1.2: return None
    after = ya[b + 1:]
    if len(after) < 3: return None
    if _med(after) - base > 0.45 * h: return None
    loss = _const_loss(PX, 0, a) + _const_loss(PX, a, b + 1) + _const_loss(PX, b + 1, n)
    return a, b, h, loss

def main():
    i_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    o_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(i_dir)):
        if name.endswith(".in"):
            with open(os.path.join(i_dir, name)) as f: d = json.load(f)
            label, onset = classify(d["timestamps"], d["values"])
            with open(os.path.join(o_dir, name[:-3] + ".out"), "w") as f:
                json.dump({"label": label, "onset_time": onset}, f)

if __name__ == "__main__":
    main()
