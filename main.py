"""Prototype classifier v3 for vibration trend bounty."""
import json, math, subprocess, os

def median(xs):
    s = sorted(xs); n = len(s)
    if n == 0: return 0.0
    return s[n//2] if n % 2 else 0.5*(s[n//2-1]+s[n//2])

def mad_scale(xs):
    if not xs: return 0.0
    m = median(xs)
    return 1.4826*median([abs(x-m) for x in xs])

def detect_floor(t, v):
    n = len(v)
    order = sorted(range(n), key=lambda i: v[i])
    sv = [v[i] for i in order]
    tmin, tmax = min(t), max(t)
    span = tmax - tmin or 1.0
    best = None
    for k in range(1, n):
        lo_n, hi_n = k, n-k
        if lo_n < 2 or hi_n < 4: continue
        if sv[k-1] <= 0: continue
        ratio = sv[k]/sv[k-1]
        if ratio < 1.5: continue
        lo_idx, hi_idx = order[:k], order[k:]
        if max(t[i] for i in hi_idx) - min(t[i] for i in hi_idx) < 2.0: continue
        overlap = (min(max(t[i] for i in lo_idx), max(t[i] for i in hi_idx))
                    - max(min(t[i] for i in lo_idx), min(t[i] for i in hi_idx))) / span
        # fine interleave: fraction of lower readings with an upper reading nearby in time
        W = max(1.0, 0.02 * span)
        hi_t = sorted(t[i] for i in hi_idx)
        import bisect as _bis
        cnt = 0
        for i in lo_idx:
            j = _bis.bisect_left(hi_t, t[i])
            near = False
            if j < len(hi_t) and hi_t[j] - t[i] <= W: near = True
            if j > 0 and t[i] - hi_t[j-1] <= W: near = True
            if near: cnt += 1
        fine = cnt / max(1, len(lo_idx))
        strong_ok = ratio >= 2.5 and (sv[k-1] < 0.2 or (overlap >= 0.40 and fine >= 0.5))
        mod_ok = 1.5 <= ratio < 2.5 and overlap >= 0.40 and fine >= 0.5
        if not (strong_ok or mod_ok): continue
        if best is None or sv[k-1] < best[0]:
            best = (sv[k-1], sv[k], k)
    if best is None:
        return t, v, set()
    thr = best[0]
    act = [(tt, vv) for tt, vv in zip(t, v) if vv > thr]
    return [a[0] for a in act], [a[1] for a in act], set(i for i, vv in enumerate(v) if vv <= thr)

def clean_glitches(t, y):
    """Isolated outlier: deviates from both sides' medians, sides agree."""
    n = len(y); keep = [True]*n
    L = math.log(2.5); A = math.log(1.8)
    for i in range(n):
        if i == 0 or i == n-1: continue
        prev = y[max(0, i-3):i]
        nxt = y[i+1:i+4]
        if len(prev) < 1 or len(nxt) < 1: continue
        mp, mn = median(prev), median(nxt)
        if abs(mp-mn) >= A: continue
        if abs(y[i]-mp) > L and abs(y[i]-mn) > L:
            # isolated only if both immediate neighbours also deviate
            if abs(y[i]-y[i-1]) > math.log(2.0) and abs(y[i]-y[i+1]) > math.log(2.0):
                keep[i] = False
    # pair pass: exactly two adjacent elevated readings separated by >2.5d
    # are a glitch pair (a real spike's readings cluster tighter); flag both.
    for i in range(1, n-1):
        if not keep[i] or not keep[i+1]: continue
        if t[i+1] - t[i] <= 2.5: continue
        prev = y[max(0, i-3):i]
        nxt = y[i+2:i+5]
        if len(prev) < 1 or len(nxt) < 1: continue
        mp, mn = median(prev), median(nxt)
        if abs(mp-mn) >= A: continue
        if (abs(y[i]-mp) > L and abs(y[i]-mn) > L and
            abs(y[i+1]-mp) > L and abs(y[i+1]-mn) > L and
            abs(y[i]-y[i-1]) > math.log(2.0) and abs(y[i+1]-y[i+2]) > math.log(2.0) if i+2 < n else False):
            keep[i] = False; keep[i+1] = False
    return keep

def count_bins(t, y, nbins=40):
    n = len(t)
    if n == 0: return [], [], []
    nb = max(1, min(nbins, n//2))
    per = n / nb
    cs, bs, ns = [], [], []
    for b in range(nb):
        s = int(round(b*per)); e = int(round((b+1)*per))
        if e <= s: continue
        cs.append(median(t[s:e])); bs.append(median(y[s:e])); ns.append(e-s)
    return cs, bs, ns

def step_scan(bs):
    """Best L1 two-level split over bin medians. Returns (k, pre, post, loss, flat_loss)."""
    B = len(bs)
    flat = median(bs)
    flat_loss = sum(abs(b-flat) for b in bs)
    best = None
    for k in range(2, B-1):
        pre = median(bs[:k]); post = median(bs[k:])
        loss = sum(abs(b-pre) for b in bs[:k]) + sum(abs(b-post) for b in bs[k:])
        if best is None or loss < best[0]:
            best = (loss, k, pre, post)
    return best, flat_loss

def first_departure(ct, cy, pre_log, thr_log, start_idx=0):
    for i in range(max(0, start_idx), len(ct)):
        w = cy[i:i+3]
        if len(w) >= 2 and median(w) >= pre_log + thr_log:
            return i
    return None


def spike_test(ct, cy, se_diff):
    """Return onset if a genuine spike is found, else None.
    Spike: elevated run (multi-reading, multi-day) departing from the series
    baseline, followed by >=7 readings back near the pre-run level."""
    import bisect as _bis
    m = len(ct)
    roll = [median(cy[i:i+3]) for i in range(m-2)]
    if not roll: return None
    k15 = max(3, int(0.15*m))
    B0 = median(cy[:k15])
    peak_v = max(roll); peak_i = roll.index(peak_v)
    if peak_i < 6: return None
    if ct[peak_i] - ct[0] < 10.0: return None
    if peak_v - B0 < max(0.3, 6*se_diff): return None
    thr = B0 + 0.5*(peak_v - B0)
    s = peak_i
    while s > 0 and roll[s-1] >= thr and ct[s] - ct[s-1] <= 7.0: s -= 1
    e = peak_i
    while e < len(roll)-1 and roll[e+1] >= thr and ct[e+1] - ct[e] <= 7.0: e += 1
    run_n = e - s + 1
    run_span = ct[min(e+2, m-1)] - ct[s]
    after = cy[e+3:]
    elev = [j for j in range(s, min(e+3, m)) if cy[j] >= thr]
    elev_span = (ct[elev[-1]] - ct[elev[0]]) if len(elev) > 1 else 0.0
    if run_n < 2 or len(elev) < 2 or elev_span < 0.5 or run_span < 1.5: return None
    if len(after) < 5: return None
    pre_local = median(cy[max(0, s-10):s]) if s > 0 else B0
    if abs(pre_local - B0) >= max(0.25, 4*se_diff): return None
    ret_local = abs(median(after) - pre_local) < max(0.20, 3*se_diff)
    ret_rel = (abs(median(after) - B0) < 0.4*(peak_v - B0)
               and abs(median(after) - B0) < max(0.30, 4*se_diff))
    if not (ret_local or ret_rel): return None
    i = first_departure(ct, cy, pre_local, 0.4*(peak_v - pre_local), start_idx=max(0, s-5))
    if i is None: return None
    return ct[0] if i == 0 else 0.5*(ct[i-1]+ct[i])

def classify(t, v):
    at, av, _ = detect_floor(t, v)
    m = len(at)
    if m < 15:
        return "insufficient_data", None, f"A: active={m}"
    if at[-1]-at[0] < 14:
        return "insufficient_data", None, f"B: span={at[-1]-at[0]:.1f}"
    y = [math.log(x) for x in av]
    keep = clean_glitches(at, y)
    ct = [tt for tt, k in zip(at, keep) if k]
    cy = [yy for yy, k in zip(y, keep) if k]
    m = len(ct)
    # noise scale from residuals vs 7-window median
    res = []
    for i in range(m):
        w = cy[max(0, i-3):i+4]
        res.append(cy[i]-median(w))
    sig = max(mad_scale(res), 0.01)
    k15 = max(3, int(0.15*m))
    B0 = median(cy[:k15]); E0 = median(cy[-k15:])
    d_end = E0 - B0
    se_med = 1.253*sig/math.sqrt(k15)
    info = f"sig={sig:.3f} d_end={d_end:.3f} B0={B0:.2f} E0={E0:.2f} m={m}"
    # --- step scan on bins ---
    cs, bs, ns = count_bins(ct, cy, 40)
    (loss, k, pre_b, post_b), flat_loss = step_scan(bs)
    step_size = abs(post_b - pre_b)
    # raw index of bin boundary k
    per = m / len(bs)
    bidx = int(round(k*per))
    bidx = max(6, min(m-7, bidx))
    # local jump around boundary (5 readings each side)
    local_jump = 0.0; jstar = bidx
    for j in range(max(6, bidx-12), min(m-7, bidx+13)):
        lp = median(cy[j-5:j]); lq = median(cy[j:j+5])
        if abs(lq-lp) > local_jump:
            local_jump = abs(lq-lp); jstar = j
    se_diff = 1.253*sig*math.sqrt(1/max(1, bidx) + 1/max(1, m-bidx))
    step_ok = step_size >= max(0.12, 6*se_diff) and local_jump >= 0.5*step_size
    info += f" | step@{cs[k] if k < len(cs) else 0:.1f} size={step_size:.3f} local={local_jump:.3f} ok={step_ok}"
    if step_ok:
        pre, post = (pre_b, post_b) if post_b > pre_b else (post_b, pre_b)
        # spike test: elevated run that ends, then returns near pre
        sp = spike_test(ct, cy, se_diff)
        if sp is not None:
            return "spike_recovery", sp, info+" spike"
        # keeps rising after the step?
        post_cy = cy[bidx:]
        if len(post_cy) >= 9:
            third = len(post_cy)//3
            if median(post_cy[-third:]) - median(post_cy[:third]) >= max(0.3, 6*se_diff):
                onset = rise_onset(ct, cy, pre_b, post_b)
                return "sustained_rise", onset, info+" rise-after-step"
        i = first_departure(ct, cy, pre_b, 0.5*step_size, start_idx=max(0, jstar-10))
        onset = ct[0] if i in (None, 0) else 0.5*(ct[i-1]+ct[i])
        return "step_stable", onset, info+" step"
    # --- gradual rise ---
    if d_end >= max(0.30, 6*se_med):
        onset = rise_onset(ct, cy, B0, E0)
        return "sustained_rise", onset, info+" rise"
    # --- spike via rolling peak (no step found) ---
    sp = spike_test(ct, cy, se_diff)
    if sp is not None:
        return "spike_recovery", sp, info+" spike2"
    # --- rule C ---
    if rule_c(ct, cy, B0, sig, se_diff):
        return "insufficient_data", None, info+" ruleC"
    return "no_change", None, info

def solve3(A, b):
    n = 3
    M = [row[:] + [bb] for row, bb in zip(A, b)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12: return None
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n+1): M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]

def kink_fit(t, y):
    """Two-line kink: line before tau, steeper line after (continuous). Subsampled.
    Returns (loss, tau, idx, a, b, c) with tau the midpoint of the argmin and the
    right edge of the near-flat region (loss within 3%), capped near the argmin."""
    m = len(t)
    if m > 1500:
        st = m // 1500 + 1
        t = t[::st]; y = y[::st]; m = len(t)
    tmax = t[-1]
    span = tmax - t[0]
    step = max(1, m // 40)
    results = []
    for idx in range(8, m - 8, step):
        tau = t[idx]
        S = [[0.0]*3 for _ in range(3)]; rhs = [0.0]*3
        for tt, yy in zip(t, y):
            x = [1.0, min(tt, tau), max(0.0, tt - tau)]
            for i in range(3):
                rhs[i] += x[i]*yy
                for j in range(3): S[i][j] += x[i]*x[j]
        sol = solve3(S, rhs)
        if sol is None: continue
        a, b, c = sol
        if c <= b or c <= 0: continue
        if c * (tmax - tau) < 0.25: continue
        loss = sum(abs(yy - (a + b*min(tt, tau) + c*max(0.0, tt-tau))) for tt, yy in zip(t, y))
        results.append((loss, tau, idx, a, b, c))
    if not results: return None
    best = min(results, key=lambda r: r[0])
    edge_tau = max(r[1] for r in results if r[0] <= best[0]*1.03)
    cap = best[1] + max(5.0, 0.02*span)
    tau_mid = 0.5*(best[1] + min(edge_tau, cap))
    # return the tau nearest the midpoint, carrying the best fit params
    near = min(results, key=lambda r: abs(r[1] - tau_mid))
    return (near[0], tau_mid, near[2], near[3], near[4], near[5])

def rise_onset(ct, cy, B0, E0):
    import bisect as _bis
    k = kink_fit(ct, cy)
    if k is None:
        return ct[len(ct)//2]
    _, tau, idx, a, b, c = k
    j = _bis.bisect_left(ct, tau)
    if j <= 0: return ct[0]
    if j >= len(ct): return ct[-1]
    return 0.5*(ct[j-1]+ct[j])

def rule_c(ct, cy, base, sig, se_diff):
    n = len(ct)
    thr = base + max(0.25, 4*se_diff)
    for k in range(2, 6):
        tail = cy[n-k:]
        pre = cy[:n-k]
        if len(pre) < 6: continue
        if median(tail) >= thr and min(tail) >= base + max(0.15, 3*se_diff):
            if median(pre[-6:]) <= base + max(0.15, 3*se_diff):
                mid = 0.5*(ct[n-k-1]+ct[n-k])
                if ct[-1]-mid < 7.0:
                    return True
    return None

def solve_one(t, v):
    # keep only finite, positive readings (spec guarantees these)
    pairs = [(tt, vv) for tt, vv in zip(t, v)
             if isinstance(tt, (int, float)) and isinstance(vv, (int, float))
             and math.isfinite(tt) and math.isfinite(vv) and vv > 0]
    if len(pairs) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    try:
        label, onset, _info = classify(ts, vs)
    except Exception:
        return {"label": "insufficient_data", "onset_time": None}
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None or not math.isfinite(onset):
            onset = ts[len(ts) // 2]
        onset = min(max(onset, ts[0]), ts[-1])
    else:
        onset = None
    return {"label": label, "onset_time": onset}

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            result = solve_one(data.get("timestamps", []), data.get("values", []))
        except Exception:
            result = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f)
            f.write("\n")

if __name__ == "__main__":
    main()
