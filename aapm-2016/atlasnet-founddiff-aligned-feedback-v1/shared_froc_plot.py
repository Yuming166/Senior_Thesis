"""Plot the validation curves only for identical patient denominators."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shared_common import OUT,cohorts,csv_rows

LABELS={"founddiff":("FoundDiff","#5b5b5b"),"fidelity_time":("Compute-matched fidelity","#2166ac"),
        "response_300":("Direct response","#b2182b"),"features_300":("Decoder features","#219470")}


def main():
    n=len(cohorts()["validation"])
    figure,axis=plt.subplots(figsize=(6.8,4.1),constrained_layout=True)
    for a,(label,color) in LABELS.items():
        r=csv_rows(OUT/"results"/("validation_froc_"+a+".csv"))
        assert r and all(int(x["cases"])==n and int(x["metastases_total"])==10 for x in r)
        p=sorted((float(x["unmatched_per_case"]),float(x["sensitivity"])) for x in r)
        recall=0
        frontier={}
        for x,y in p:
            recall=max(y,recall)
            frontier[x]=recall
        axis.step(list(frontier),list(frontier.values()),where="post",label=label,color=color,lw=2)
    axis.set_xlim(0,6)
    axis.set_ylim(0,1.02)
    axis.set_xlabel("Unmatched alarms per patient")
    axis.set_ylabel("Metastasis sensitivity")
    axis.set_title("Locked validation cohort · 8 patients, 10 annotated metastases")
    axis.grid(axis="y",color="#e1e1e1",linewidth=.7)
    axis.spines[['top','right']].set_visible(False)
    axis.legend(frameon=False,loc="lower right",fontsize=8)
    figure.savefig(OUT/"results/验证集等报警FROC.png",dpi=180)


if __name__=="__main__":
    main()
