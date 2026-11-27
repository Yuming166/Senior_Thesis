"""Create quantified guidance from independent Astra nominations and original low-dose pixels only."""
from hashlib import file_digest
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/"runs"


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def atomic_json(path,value):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(path)


def save_prompt(trial, response):
    base=(trial/"prompts/direct.txt").read_text()
    nominations=response["candidates"]
    assert all(0<=c["x"]<512 and 0<=c["y"]<512 and 1<=c["z"]<=4 and 1<=c["confidence"]<=3 for c in nominations)
    nomination=max(nominations,key=lambda r:r["confidence"],default=None)
    source=json.loads((trial/"inputs/source.json").read_text())
    assert sha(Path(source["image"]))==source["image_sha256"]
    source["candidate"]={"x":nomination["x"],"y":nomination["y"]} if nomination else {"x":-1000,"y":-1000}
    atomic_json(trial/"inputs/manifest.json",source)
    stats=[]
    prompt=base
    if nomination:
        x,y=(nomination[k] for k in ("x","y"))
        slope=nib.load(source["source_nifti"]).header.get_zooms()
        yy,xx=np.ogrid[:512,:512]
        d=np.hypot((xx-x)*slope[0],(yy-y)*slope[1])
        core,ring = d<=5, (d>=14)&(d<=19)
        reference=Image.open(source["image"]).convert("L")
        for p in source["panels"]:
            pixels=np.asarray(reference.crop(tuple(p["bbox_xyxy"])))
            center,surround=(float(np.median(pixels[roi])) for roi in (core,ring))
            stats.append(dict(panel=p["index"]+1,core=center,annulus=surround,difference=surround-center))
        content=" ".join(nomination["observation"].split())
        # This observation is from a no-tool, four-image-only read. It is treated as a source-image hypothesis.
        prompt+= ("\nLow-dose reader observation in panel "+str(nomination["z"])+
                  f", around column {x}, row {y} in each relevant 512 by 512 panel (origin top left). "+
                  "Treat this as an uncertain observation from the source itself. "+content[:380]+"\n")
        prompt+= ("Use the supplied input's 8-bit grayscale values as brightness anchors. "
                  f"Measure around column {x}, row {y} in each panel. The core is a small disk with "
                  f"pixel radii {5/slope[0]:.1f} by {5/slope[1]:.1f}. The surrounding band has radii "
                  f"{14/slope[0]:.1f}–{19/slope[0]:.1f} pixels horizontally and "
                  f"{14/slope[1]:.1f}–{19/slope[1]:.1f} pixels vertically. "
                  "The source core median, surrounding median, and signed surrounding-minus-core difference for each panel are:\n")
        for s in stats:
            allowed=max(1,0.1*abs(s["difference"]))
            prompt+=f"Panel {s['panel']}: {s['core']:g}, {s['annulus']:g}, {s['difference']:+g} (difference tolerance ±{allowed:g}).\n"
        prompt+= ("Aim to retain each median within 5 gray levels and each signed difference within its tolerance. "
                  "Preserve slice-specific fading, natural irregular texture, and uncertain borders. If needed use less local smoothing. "
                  "Use these regions only for measurement. Do not paint a disk or ring, change the window, invent a lesion, "
                  "sharpen an uncertain outline, or replicate a focus between panels. Return only four unannotated images in the specified layout.\n")
    (trial/"prompts/guided.txt").write_text(prompt)
    atomic_json(trial/"prompts/guidance.json",dict(nominations=len(nominations),used=nomination,
                 stats=stats,direct_fallback=nomination is None,reader_asset_hashes=response["image_sha256"],
                 reader_raw_event_log=response["event_log"]))
    return nomination


def main():
    plan=json.loads((ROOT/"admin/plan.json").read_text())
    logs={}
    threads=set()
    for p in plan:
        id=p["id"]
        f=ROOT/"raw"/f"{id}.json"
        response=json.loads(f.read_text())
        assert response["model_requested"]=="gpt-6.2-astra"
        event=ROOT/"raw"/response["event_log"]
        events=[json.loads(s) for s in event.read_text().splitlines() if s.startswith("{")]
        thread=next(r["thread_id"] for r in events if r["type"]=="thread.started")
        assert thread not in threads
        threads.add(thread)
        assert any(r["type"]=="turn.completed" for r in events)
        assert all(r["item"]["type"] in ("agent_message","reasoning") or
                   (r["item"]["type"]=="error" and r["item"].get("message","").startswith("Falling back from WebSockets to HTTPS transport."))
                   for r in events if r.get("item"))
        assert response["image_sha256"]==[i["sha256"] for i in p["images"]]
        stderr=event.with_suffix(".stderr").read_text().lower()
        assert "falling back to default model" not in stderr and "unsupported model" not in stderr
        for v in (f,event):
            logs[str(v.relative_to(ROOT))]=sha(v)
        pick=save_prompt(RUNS/id,response)
        print(id,"Astra nominations",len(response["candidates"]),"top confidence",pick["confidence"] if pick else 0,flush=True)
    for f in sorted(RUNS.glob("*")):
        for v in ("prompts/direct.txt","prompts/guided.txt","prompts/guidance.json","inputs/manifest.json","inputs/source.png"):
            logs[str((f/v).relative_to(ROOT))]=sha(f/v)
    atomic_json(ROOT/"admin/generation_inputs_frozen.json",logs)


if __name__=="__main__":
    main()
