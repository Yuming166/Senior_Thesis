"""Render transparent-to-reader aliases and keep reference-condition metadata out of the prompts."""
import csv
from hashlib import file_digest
import json
from pathlib import Path
import random

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
PREV = BASE / "atlasnet-slab-reference-five-v1"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def save(path, value):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(path)


def main():
    with (PREV/"results/逐目标四层对照.csv").open(encoding="utf-8-sig") as f:
        trials=[r for r in csv.DictReader(f) if int(r["hybrid_target_hit"])]
    assert len(trials)==4
    random.Random(251121).shuffle(trials)
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",17)
    small=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",13)
    plan, anchors = [], {}
    for index, row in enumerate(trials,1):
        tag=f"M{index:02d}"
        trial=ROOT/"runs"/tag
        inputs=trial/"inputs"
        inputs.mkdir(parents=True,exist_ok=True)
        (trial/"outputs").mkdir(exist_ok=True)
        (trial/"prompts").mkdir(exist_ok=True)
        pid,target=row["case"],row["target"]
        source=BASE/"detectors-v1/ct"/f"{pid}.nii"
        source_sha=digest(source)
        geo=json.loads(source.with_suffix(".json").read_text())
        swap=json.loads((PREV/"runs"/target/"reconstruction/routine_four/qc.json").read_text())
        assert swap["source_sha256"]==source_sha
        scan=nib.load(source)
        assert scan.shape[:2]==(512,512)
        tiles=Image.new("L",(1024,1024))
        reader=Image.new("L",(1100,1086),28)
        draw=ImageDraw.Draw(reader)
        panels=[]
        for i, inst in enumerate(swap["replaced_instances"]):
            z=geo["instance"].index(inst)
            original=np.asarray(scan.dataobj[:,:,z],dtype=np.float32).T
            raster=Image.fromarray(np.rint(np.clip((original+20.)/180.,0.,1.)*255.).astype(np.uint8))
            y,x=divmod(i,2)
            xx,yy=x*512,y*512
            ox,oy=x*550+30,y*543+25
            tiles.paste(raster,(xx,yy))
            reader.paste(raster,(ox,oy))
            draw.text((ox+8,oy-23),f"Z {i+1:03d}",font=font,fill=255)
            for at in (128,256,384):
                draw.text((ox+at-10,oy-17),str(at),font=small,fill=207)
                draw.line((ox+at,oy-4,ox+at,oy-1),fill=224)
                draw.text((ox-28,oy+at-8),str(at),font=small,fill=207)
                draw.line((ox-4,oy+at,ox-1,oy+at),fill=224)
            panels.append(dict(index=i,z_index=z,bbox_xyxy=[xx,yy,xx+512,yy+512],dicom_instance=inst))
        f=inputs/"source.png"
        tiles.save(f)
        f_read=ROOT/"reader"/f"{tag}.png"
        reader.save(f_read)
        save(inputs/"source.json",dict(case=pid,source_nifti=str(source),source_sha256=source_sha,
                                       image=str(f),image_sha256=digest(f),panels=panels))
        anchors[tag]={"case":pid,"target":target,"slab_control":row}
        plan.append(dict(id=tag,alias=tag,start=1,stop=4,images=[dict(file=f_read.name,sha256=digest(f_read))]))
        prompt=(BASE/"astra-gptimage-paired-pilot-v1/protocol/direct.txt").read_text()
        assert "128, 129, 130, 131" in prompt
        (trial/"prompts/direct.txt").write_text(prompt.replace("Row-major order is slice 128, 129, 130, 131.",
                   "In row-major order the quadrants are contiguous panels 1, 2, 3 and 4."))
    save(ROOT/"admin/anchors.json",anchors)
    save(ROOT/"admin/plan.json",plan)
    print("Prepared four verified low-dose inputs and anonymous reader packets.",flush=True)


if __name__=="__main__":
    main()
