"""Plot native mechanism panels and the two detector operating curves."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import nibabel as nib
import numpy as np

from multi_common import ARMS, EXP
from shared_common import csv_rows, locate
from shared_score import refs, source


NAMES={"founddiff":"FoundDiff","response_300":"Previous direct feedback",
       "multi_A":"A · Fidelity","multi_B":"B · Recovery","multi_C":"C · Retention",
       "multi_D":"D · Recovery + retention","multi_A_time":"A · Compute matched"}
COLORS=("#222222","#125ba4","#c57020","#27856c","#971f51","#6b52a3")


def curves(previous):
    names=("founddiff","response_300") if previous else ("founddiff",*ARMS)
    fig,panels=plt.subplots(1,2,figsize=(10.3,4.15),constrained_layout=True,sharey=True)
    for axis,observer,limit in zip(panels,("atlas","clip"),(2.5,5.2)):
        for i,name in enumerate(names):
            rows=csv_rows(EXP/"results"/f"{observer}_FROC_{name}.csv")
            points=sorted((float(x["unmatched_per_case"]),int(x["metastases"])/int(x["denominator"])) for x in rows)
            front={}
            keep=0.
            for x,y in points:
                keep=max(y,keep)
                front[x]=keep
            if points[-1][0] < limit:
                front[limit]=keep
            axis.step(list(front),list(front.values()),where="post",color=COLORS[i],label=NAMES[name],
                      lw=1.9,linestyle=["solid","dashed","dashdot","dotted","solid","dashed"][i])
        for b in (.5,1.):
            axis.axvline(b,color="#cccccc",linewidth=.8,zorder=0)
        axis.set_xlim(0,limit)
        axis.set_ylim(.0,1.025)
        axis.set_xlabel("Unmatched alarms / patient")
        axis.set_title("AtlasNet candidate pool" if observer=="atlas" else "CLIP component ranking")
        axis.grid(axis="y",color="#eeeeee")
        axis.spines[["top","right"]].set_visible(False)
    panels[0].set_ylabel("Metastasis sensitivity")
    panels[1].legend(loc="lower right",frameon=False,fontsize=8)
    fig.suptitle("Eight development patients · ten verified metastases")
    fig.savefig(EXP/"results"/("历史观察器FROC.png" if previous else "双观察器FROC.png"),dpi=190)
    plt.close(fig)


def mechanism():
    case="L160"
    arms=("founddiff","response_300","multi_mech_local","multi_mech_outer","routine")
    titles=("FoundDiff","Full correction","Local only","Outside only","Routine dose")
    paths=[source(case,a,"validation")[0] if a!="routine" else locate(case)/"routine.nii" for a in arms]
    images=[nib.load(p) for p in paths]
    lesion=next(r for r in refs(case,images[0])[0] if r["lesion"]=="L160_3")
    x,y,z=(float(lesion["native_"+k]) for k in "xyz")
    sx,sy,_=map(float,images[0].header.get_zooms()[:3])
    n,m=(round(29/s) for s in (sx,sy))
    x0,x1=round(x)-n,round(x)+n
    y0,y1=round(y)-m,round(y)+m
    extent=[(x0-x-.5)*sx,(x1-x-.5)*sx,(y0-y-.5)*sy,(y1-y-.5)*sy]
    fig,ax=plt.subplots(3,5,figsize=(11,6.8),constrained_layout=True)
    for i,(name,img) in enumerate(zip(titles,images,strict=True)):
        p=tuple(slice(lo,hi) for lo,hi in ((x0,x1),(y0,y1)))
        for row,d in enumerate((-1,0,1)):
            ct=np.asarray(img.dataobj[(*p,round(z)+d)]).T
            axis=ax[row,i]
            axis.imshow(ct,cmap="gray",origin="lower",vmin=-20,vmax=130,extent=extent,interpolation="nearest")
            if d==0:
                axis.add_patch(Circle((0,0),lesion["radius"]*min(sx,sy),fill=False,color="#ffcb62",
                                      linewidth=.8,linestyle="dashed"))
            axis.set_axis_off()
            if row==0:
                axis.set_title(name)
            if i==0:
                axis.text(-.06,.5,f"z {d:+d}",transform=axis.transAxes,ha="right",va="center",fontsize=9)
    fig.suptitle("L160_3 · Known-location mechanism check · W/L 150/55 HU")
    fig.savefig(EXP/"results/L160_3干预原始切片.png",dpi=160)
    plt.close(fig)


def deltas(previous):
    case="L160"
    arms=("fidelity_time","response_300","features_300") if previous else ARMS
    b_path,p=source(case,"founddiff","validation")
    mask=nib.load(p/"segmentation.nii.gz")
    b=nib.load(b_path)
    h=nib.load(locate(case)/"routine.nii")
    row=next(r for r in refs(case,b)[0] if r["lesion"]=="L160_3")
    z=round(float(row["native_z"]))
    liver=np.asarray(mask.dataobj[:,:,z])>=14
    xx,yy=np.where(liver)
    a=(slice(max(xx.min()-9,0),xx.max()+10),slice(max(yy.min()-9,0),yy.max()+10))
    target=(float(row["native_x"])-a[0].start,float(row["native_y"])-a[1].start)
    base=np.asarray(b.dataobj[(*a,z)],dtype=np.float32)
    truth=np.asarray(h.dataobj[(*a,z)],dtype=np.float32)
    keep=liver[a]
    fig,grid=plt.subplots(2,len(arms),figsize=(2.2*len(arms),4.6),constrained_layout=True,squeeze=False)
    for i,name in enumerate(arms):
        img=nib.load(source(case,name,"validation")[0])
        ct=np.asarray(img.dataobj[(*a,z)],dtype=np.float32)
        for j,q in enumerate((ct-base,np.abs(ct-truth)-np.abs(base-truth))):
            axis=grid[j,i]
            picture=axis.imshow(np.where(keep,q,np.nan).T,origin="lower",vmin=-15,vmax=15,cmap="RdBu_r")
            axis.add_patch(Circle(target,row["radius"],fill=False,color="#2d2525",linewidth=.75))
            axis.set_axis_off()
            if j==0:
                axis.set_title(NAMES.get(name,{"fidelity_time":"Previous fidelity","features_300":"Previous features"}.get(name,name)),fontsize=9)
            if i==0:
                axis.text(-.06,.5,("HU change","Absolute error change")[j],transform=axis.transAxes,rotation=90,
                          va="center",ha="right",fontsize=9)
    fig.colorbar(picture,ax=grid,shrink=.64,label="HU")
    fig.suptitle("L160_3 · Native liver slice · Routine dose as paired reference")
    fig.savefig(EXP/"results"/("上一轮HU改动与误差.png" if previous else "本轮HU改动与误差.png"),dpi=175)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--previous",action="store_true")
    x=p.parse_args()
    curves(x.previous)
    if x.previous:
        mechanism()
    deltas(x.previous)
