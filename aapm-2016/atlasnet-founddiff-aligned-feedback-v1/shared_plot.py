"""Plot paired error and the matched official-window response for the two training sites."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shared_common import ARMS,OUT,csv_rows

STYLES={"fidelity":("Fidelity","#2166ac"),"response":("Direct response","#b2182b"),"features":("Decoder features","#219470")}


def main():
    fig,ax=plt.subplots(2,2,figsize=(9.0,5.7),constrained_layout=True)
    for j,lesion in enumerate(("L229_1","L229_3")):
        for arm in ARMS:
            rows=[r for r in csv_rows(OUT/"results"/(arm+"_curves.csv")) if r["lesion"]==lesion]
            steps=[int(r["step"]) for r in rows]
            title,color=STYLES[arm]
            ax[0,j].plot(steps,[float(r["mae"]) for r in rows],label=title,color=color,marker="o",linewidth=1.8)
            if arm=="fidelity":
                exact=OUT/"results/fidelity_正式窗口原始响应.csv"
                if exact.is_file():
                    observed=[r for r in csv_rows(exact) if r["lesion"]==lesion]
                    if observed:
                        ax[1,j].plot([int(r["step"]) for r in observed],[float(r["raw_native_logit"]) for r in observed],
                                     color=color,marker="o",linewidth=1.8)
                        ax[1,j].axhline(float(observed[0]["matched_reference_logit"]),color="#444444",ls=":",linewidth=1.0)
            else:
                ax[1,j].plot(steps,[float(r["response"]) for r in rows],color=color,marker="o",linewidth=1.8)
        ax[0,j].set_title(lesion)
        for a in ax[:,j]:
            a.set_xticks([0,25,100,300])
            a.grid(axis="y",color="#e4e4e4",linewidth=.7)
            a.spines[['right','top']].set_visible(False)
        ax[1,j].set_xlabel("Optimizer updates after shared warm-up")
    ax[0,0].set_ylabel("Local paired MAE (HU)")
    ax[1,0].set_ylabel("Official-window pooled logit")
    ax[0,0].legend(loc="upper right",frameon=False,fontsize=8)
    fig.savefig(OUT/"results/L229_共享模型训练曲线.png",dpi=170)


if __name__=="__main__":
    main()
