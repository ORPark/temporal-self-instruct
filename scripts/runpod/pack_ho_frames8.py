"""Local: pack the held-out frame pickles (MotionBench dev, TVBench) with only the 8-frame budget, for upload to a
pod (stage 36; the 9B pod's TVBench download stalled, stage 19 log 12-05 01:20). Frames do not depend on the model:
each pod encodes its own features from them (encode_feats.py).
Output: <out> = tar.gz with frames/motionbench/*.pkl and frames/tvbench/*.pkl ({"n_frames", "fps", "frames": {8: [...]}}),
plus <out>.md5. Extract on the pod with `tar xzf ho_frames8.tgz -C data`.
usage: python scripts/runpod/pack_ho_frames8.py data/_upload/ho_frames8.tgz"""
import hashlib, io, os, pickle, sys, tarfile

SRC = "data/frames"
BENCHES = ("motionbench", "tvbench")


def main(out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    n = {}
    with tarfile.open(out, "w:gz", compresslevel=1) as tf:     # frames are JPEG bytes: compression gains little
        for b in BENCHES:
            names = sorted(f for f in os.listdir(os.path.join(SRC, b)) if f.endswith(".pkl"))
            for f in names:
                rec = pickle.load(open(os.path.join(SRC, b, f), "rb"))
                assert len(rec["frames"][8]) == 8, (b, f)
                data = pickle.dumps({"n_frames": rec["n_frames"], "fps": rec["fps"], "frames": {8: rec["frames"][8]}})
                ti = tarfile.TarInfo(f"frames/{b}/{f}"); ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            n[b] = len(names)
            print(b, n[b], "files", flush=True)
    h = hashlib.md5()
    with open(out, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    open(out + ".md5", "w").write(f"{h.hexdigest()}  {os.path.basename(out)}\n")
    print("wrote", out, f"{os.path.getsize(out) / 2**20:.0f} MB", "md5", h.hexdigest(), n)


if __name__ == "__main__":
    main(sys.argv[1])
