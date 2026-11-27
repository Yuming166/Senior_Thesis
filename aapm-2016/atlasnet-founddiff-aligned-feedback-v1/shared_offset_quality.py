"""Resolve a consistent viewer-coordinate origin only with independent screenshot matches."""
import csv,io
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import nibabel as nib
import numpy as np
from PIL import Image

from shared_common import OUT,TCIA,csv_rows,locate,read,save,write_rows
from tcia_index import ARCHIVE


def review():
    cases=("L077","L203")
    table={c:csv_rows(OUT/"results"/(c+"_geometry.csv")) for c in cases}
    meta={r["lesion"]:r for r in csv_rows(TCIA/"results/37例逐灶临床标注关联.csv")}
    overview={}
    with ZipFile(ARCHIVE) as az:
        for case,rs in table.items():
            path=locate(case)
            ct=nib.load(path/"routine.nii")
            spacing=np.array(ct.header.get_zooms()[:2])
            x=np.array([[float(q[k]) for k in ("native_x","native_y")] for q in rs])
            y=np.array([[float(q[k]) for k in ("workbook_x","workbook_y")] for q in rs])
            offset=(x-y)*spacing
            inliers=[dict(row) for row in rs]
            mode=np.median(offset,axis=0)
            residual=[]
            for n,row in enumerate(inliers):
                expected=np.median(np.delete(offset,n,axis=0),axis=0)
                e=float(np.linalg.norm(offset[n]-expected))
                residual.append(e)
                assert e<.7, (case,n,e)
                assert float(row["correlation"])>.96 and int(row["inliers"])>=300
                assert float(row["next_plane_margin"])>.02 and int(row["marker_angular_coverage"])>=7
                assert abs(int(row["dicom_instance"])-int(row["workbook_z"])-
                           round(np.median([int(p["dicom_instance"])-int(p["workbook_z"]) for p in rs])))<=1
                row["matched"]=True
                row["reason"]="series-wide viewer origin checked by leave-one-out independent screenshot matches"
            target=OUT/"results"/(case+"_geometry.csv")
            temp=target.with_name(case+"_geometry_before_origin_qc.csv")
            if not temp.exists():
                write_rows(temp,rs)
            write_rows(target,inliers)
            overview[case]=dict(lesions=[r["lesion"] for r in rs],median_xy_offset_mm=mode.tolist(),
                                max_leave_one_out_residual_mm=max(residual),
                                scope="training coordinates only; no detector outputs were read")
            row=inliers[0]
            image=Image.open(io.BytesIO(az.read(meta[row["lesion"]]["screenshot_member"]))).convert("RGB")
            z=int(row["native_z"])
            fig,axis=plt.subplots(1,2,figsize=(7,3.5),facecolor="white",constrained_layout=True)
            axis[0].imshow(image)
            axis[0].set_title("Official screenshot")
            axis[1].imshow(np.asanyarray(ct.dataobj[:,:,z]).T,cmap="gray",vmin=-115,vmax=245)
            axis[1].add_patch(Circle((float(row["native_x"]),float(row["native_y"])),float(row["workbook_radius"]),
                            fill=False,color="#43d96b",linewidth=1))
            axis[1].set_title("Screenshot-confirmed native CT")
            for ax in axis:
                ax.axis("off")
            fig.savefig(OUT/"results"/(case+"_origin_geometry_qc.png"),dpi=145)
            plt.close(fig)
    save(OUT/"admin"/"train_viewer_origin_qc.json",overview)
    for k,o in overview.items():
        print(k,o,flush=True)


if __name__=="__main__":
    review()
