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
    print("DONE", j, flush=True)
