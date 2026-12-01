"""Download model + benchmark/training raw files (sequential, resumable)."""
import os, sys
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from huggingface_hub import hf_hub_download, snapshot_download
RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
jobs = sys.argv[1:]
for j in jobs:
    if j.startswith("model:"):
        snapshot_download(j.split(":", 1)[1])
    elif j == "model2b":
        snapshot_download("Qwen/Qwen3.5-2B")
    elif j == "model4b":
        snapshot_download("Qwen/Qwen3.5-4B")
    elif j == "tempcompass":
        for f in ["multi-choice/test-00000-of-00001.parquet", "yes_no/test-00000-of-00001.parquet",
                  "caption_matching/test-00000-of-00001.parquet", "captioning/test-00000-of-00001.parquet",
                  "tempcompass_videos.zip"]:
            hf_hub_download("lmms-lab/TempCompass", f, repo_type="dataset", local_dir=f"{RAW}/tempcompass")
    elif j == "vinoground":
        for f in ["vinoground.csv", "vinoground_lmmseval.csv", "vinoground_textscore.json",
                  "vinoground_videoscore.json", "vinoground_videos.zip"]:
            hf_hub_download("HanSolo9682/Vinoground", f, repo_type="dataset", local_dir=f"{RAW}/vinoground")
    elif j == "vinoground_concat":
        hf_hub_download("HanSolo9682/Vinoground", "vinoground_videos_concated.zip", repo_type="dataset", local_dir=f"{RAW}/vinoground")
    elif j == "tomato_meta":
        hf_hub_download("lmms-lab/TOMATO", "data/test-00000-of-00001.parquet", repo_type="dataset", local_dir=f"{RAW}/tomato")
    elif j.startswith("tomato_part"):
        n = j[-1]
        hf_hub_download("lmms-lab/TOMATO", f"part_00{n}.zip", repo_type="dataset", local_dir=f"{RAW}/tomato")
    elif j == "nextqa":
        for f in ["0_30_s_nextqa/0_30_s_nextqa_mc_qa_processed.json", "0_30_s_nextqa/0_30_s_nextqa_oe_qa_processed.json",
                  "0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz"]:
            hf_hub_download("lmms-lab/LLaVA-Video-178K", f, repo_type="dataset", local_dir=f"{RAW}/llava_video")
    elif j == "motionbench_dev":
        # stage 17: only the videos of QA whose answers are public (dev); the test half has no answers.
        # Prints counts only (blind rule: no question text before the stage-17 data design is committed).
        import json
        from huggingface_hub import HfApi
        meta = hf_hub_download("THUDM/MotionBench", "MotionBench/video_info.meta.jsonl", repo_type="dataset",
                               local_dir=f"{RAW}/motionbench")
        rows = [json.loads(l) for l in open(meta, encoding="utf-8")]
        dev = [r for r in rows if any(q.get("answer") not in (None, "", "NA") for q in (r.get("qa") or []))]
        by_name = {}                       # meta video_path is a bare file name; files sit in MotionBench/<source>/
        for s in HfApi().dataset_info("THUDM/MotionBench").siblings:
            if s.rfilename.startswith("MotionBench/") and s.rfilename.count("/") == 2:
                by_name[s.rfilename.rsplit("/", 1)[1]] = s.rfilename
        want, miss = set(), 0
        for r in dev:
            p = by_name.get(os.path.basename(r["video_path"]))
            if p:
                want.add(p)
            else:
                miss += 1
        print(f"motionbench dev rows {len(dev)}, videos to fetch {len(want)}, unmatched paths {miss}", flush=True)
        snapshot_download("THUDM/MotionBench", repo_type="dataset", allow_patterns=sorted(want),
                          local_dir=f"{RAW}/motionbench", max_workers=4)
    elif j == "tvbench":
        snapshot_download("FunAILab/TVBench", repo_type="dataset", local_dir=f"{RAW}/tvbench", max_workers=4)
    print("DONE", j, flush=True)
