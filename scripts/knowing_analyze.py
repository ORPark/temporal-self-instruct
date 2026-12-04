"""Stage 20 analysis of knowing_tai.py probe outputs (CPU).

Per run (outputs/knowing/<run>/probe.npz):
  using   output accuracy over both orientations (2 x 1,170 decisions; the label flips under reversal), the rate
          of items answered correctly in BOTH orientations, and the flip rate of the answer.
  tauhat  TAI profile: mean over items of ||h_orig - h_rev|| / ||h_orig|| at the last prompt token, per layer,
          on 50 fixed items (random.Random(0) over sorted qids, as TAI's 50 pairs) and on all items; the same for
          the video-irrelevant control question. L_src = argmax over layers 1..nL-1 (50 items) -> profile.json
          (input of the TAI mode).
  knowing linear probe per layer predicting the correct answer of THIS orientation from the last prompt token's
          layer output. Both orientations of an item share the question and have opposite labels, so a probe
          that reads only the question is at 50 %. GroupKFold(5) by video; StandardScaler -> PCA(256) ->
          logistic regression, C in {0.01, 0.1, 1} chosen by an inner GroupKFold(3) on the training folds.
Comparisons against --ref at the ref run's L_src (fixed before any comparison): video-cluster bootstrap (2000)
of gap = probe - output within a run, and of delta(output) - delta(probe) between runs.
usage: knowing_analyze.py --runs base,lm_s2,tsn_s1,tsn_s2,vtc --ref base [--layers all|L]"""
import argparse, json, os, random
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

OUT = "outputs/knowing"
CS = (0.01, 0.1, 1.0)


def fit_predict(Xtr, ytr, Xte, C):
    sc = StandardScaler().fit(Xtr)
    k = min(256, Xtr.shape[0] - 1, Xtr.shape[1])
    pca = PCA(k, random_state=0).fit(sc.transform(Xtr))
    clf = LogisticRegression(C=C, max_iter=3000).fit(pca.transform(sc.transform(Xtr)), ytr)
    return clf.predict(pca.transform(sc.transform(Xte)))


def probe_layer(X, y, g):
    """Out-of-fold predictions with inner C selection."""
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(5).split(X, y, g):
        best, bestC = -1, CS[0]
        for C in CS:
            acc = []
            for itr, ite in GroupKFold(3).split(X[tr], y[tr], g[tr]):
                acc.append((fit_predict(X[tr][itr], y[tr][itr], X[tr][ite], C) == y[tr][ite]).mean())
            if np.mean(acc) > best:
                best, bestC = np.mean(acc), C
        pred[te] = fit_predict(X[tr], y[tr], X[te], bestC)
    return pred


def analyse(run, layers):
    d = np.load(os.path.join(OUT, run, "probe.npz"))
    Ho, Hr, gold = d["H_orig"], d["H_rev"], d["gold"].astype(int)
    N, nL = Ho.shape[0], Ho.shape[1]
    vid, qid, dim = d["vid"], d["qid"], d["dim"]
    po, pr = d["S_orig"].argmax(1), d["S_rev"].argmax(1)
    out_o, out_r = (po == gold), (pr == 1 - gold)
    res = {"run": run, "n_items": int(N), "n_layers": int(nL),
           "out_acc": float(np.r_[out_o, out_r].mean() * 100), "out_both": float((out_o & out_r).mean() * 100),
           "out_flip": float((po != pr).mean() * 100)}
    order = np.argsort(qid)
    sub = np.array(sorted(random.Random(0).sample(list(order), min(50, N))))   # N < 50 only in smoke runs
    def tauhat(A, B, idx):
        A, B = A[idx].astype(np.float32), B[idx].astype(np.float32)
        return (np.linalg.norm(A - B, axis=-1) / np.linalg.norm(A, axis=-1)).mean(0).tolist()
    th50, thall = tauhat(Ho, Hr, sub), tauhat(Ho, Hr, np.arange(N))
    thc = tauhat(d["Hc_orig"], d["Hc_rev"], np.arange(d["Hc_orig"].shape[0]))
    Ls = int(np.argmax(th50[:-1])) + 1
    prof = {"tau_hat": th50, "L_src": Ls, "tau_hat_all": thall, "tau_hat_ctrl": thc, "subset_qids": qid[sub].tolist()}
    json.dump(prof, open(os.path.join(OUT, run, "profile.json"), "w"), indent=1)
    res.update(L_src=Ls, tau_hat_all=thall, tau_hat_ctrl=thc)
    y = np.r_[gold, 1 - gold]
    g = np.r_[vid, vid]
    res["probe"] = {}
    per_item = {}
    for l in (range(1, nL + 1) if layers == "all" else [int(x) for x in layers.split(",")]):
        X = np.concatenate([Ho[:, l - 1], Hr[:, l - 1]]).astype(np.float32)
        p = probe_layer(X, y, g)
        ok = (p == y)
        per_item[l] = (ok[:N], ok[N:])
        res["probe"][l] = {"acc": float(ok.mean() * 100), "both": float((ok[:N] & ok[N:]).mean() * 100)}
        print(f"  {run} layer {l:2d}: probe acc {ok.mean() * 100:5.1f}  both {(ok[:N] & ok[N:]).mean() * 100:5.1f}  tauhat {thall[l - 1]:.4f} (ctrl {thc[l - 1]:.4f})", flush=True)
    res["by_dim_out"] = {str(k): float(np.r_[out_o[dim == k], out_r[dim == k]].mean() * 100) for k in sorted(set(dim))}
    return res, per_item, (out_o, out_r), vid


def cluster_boot(vals_by_vid, n=2000, seed=0):
    """vals_by_vid: dict vid -> array of per-item values; resample videos."""
    v = list(vals_by_vid)
    rng = np.random.default_rng(seed)
    sums = np.array([vals_by_vid[k].sum() for k in v]); cnts = np.array([len(vals_by_vid[k]) for k in v])
    idx = rng.integers(0, len(v), size=(n, len(v)))
    b = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(sums.sum() / cnts.sum()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def by_vid(vid, x):
    out = {}
    for v_, xi in zip(vid, x):
        out.setdefault(v_, []).append(xi)
    return {k: np.array(v_) for k, v_ in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ref", default="base")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--out", default=os.path.join(OUT, "summary.json"))
    ap.add_argument("--fixed_layer", type=int, default=None, help="default: the ref run's L_src (pre-registered: base L_src)")
    a = ap.parse_args()
    runs = a.runs.split(",")
    R, P, O, V = {}, {}, {}, {}
    for r in runs:
        R[r], P[r], O[r], V[r] = analyse(r, a.layers)
    Lref = a.fixed_layer if a.fixed_layer is not None else R[a.ref]["L_src"]
    rep = {"ref": a.ref, "L_fixed": Lref, "runs": R, "within": {}, "vs_ref": {}}
    print(f"\nfixed layer = {Lref}" + ("" if a.fixed_layer is not None else f" ({a.ref} L_src)"))
    print(f"{'run':10s} {'out acc':>8s} {'out both':>9s} {'flip':>6s} {'probe acc':>10s} {'probe both':>11s}  gap(probe-out) [95% CI]")
    for r in runs:
        if Lref not in P[r]:
            continue
        po_, pr_ = P[r][Lref]; oo, orr = O[r]
        gap = by_vid(V[r], (po_.astype(float) + pr_.astype(float)) / 2 - (oo.astype(float) + orr.astype(float)) / 2)
        m_, ci = cluster_boot(gap)
        rep["within"][r] = {"gap": m_ * 100, "ci": [c * 100 for c in ci]}
        print(f"{r:10s} {R[r]['out_acc']:8.1f} {R[r]['out_both']:9.1f} {R[r]['out_flip']:6.1f} {R[r]['probe'][Lref]['acc']:10.1f} {R[r]['probe'][Lref]['both']:11.1f}  {m_ * 100:+.1f} [{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]")
    for r in runs:
        if r == a.ref or Lref not in P[r]:
            continue
        assert list(V[r]) == list(V[a.ref]), "item order differs"
        d_out = (O[r][0].astype(float) + O[r][1] - O[a.ref][0] - O[a.ref][1]) / 2
        d_prb = (P[r][Lref][0].astype(float) + P[r][Lref][1] - P[a.ref][Lref][0] - P[a.ref][Lref][1]) / 2
        mo, cio = cluster_boot(by_vid(V[r], d_out)); mp, cip = cluster_boot(by_vid(V[r], d_prb))
        md, cid = cluster_boot(by_vid(V[r], d_out - d_prb))
        rep["vs_ref"][r] = {"d_out": [mo * 100, [c * 100 for c in cio]], "d_probe": [mp * 100, [c * 100 for c in cip]],
                            "d_out_minus_d_probe": [md * 100, [c * 100 for c in cid]]}
        print(f"{r} - {a.ref}: d_out {mo * 100:+.1f} [{cio[0] * 100:+.1f},{cio[1] * 100:+.1f}]  d_probe {mp * 100:+.1f} [{cip[0] * 100:+.1f},{cip[1] * 100:+.1f}]  d_out-d_probe {md * 100:+.1f} [{cid[0] * 100:+.1f},{cid[1] * 100:+.1f}]")
    json.dump(rep, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
