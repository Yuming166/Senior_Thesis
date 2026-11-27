"""Analyze local, image-domain signal-insertion pairs. No test cohort; no estimates of clinical performance."""
import csv,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager

R=Path(__file__).resolve().parent
names={'raw':'低剂量原始图块','first':'生成首版','random':'随机选一版','best':'评分最高版','gated':'原图约束择优','feedback':'自适应反馈重生成','sham':'镜像位置假反馈','repeat':'重复生成'}
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write(p,arr):
    if not arr:return
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=arr[0]);w.writeheader();w.writerows(arr)
def quantile90(nulls):
    # Patient-weighted 90th percentile, in score units; strict > marks a hit, conserves the tail with ties.
    v=np.concatenate(nulls); w=np.concatenate([np.full(len(a),1/(len(a)*len(nulls))) for a in nulls])
    order=np.argsort(v,kind='stable')
    return float(v[order][min(np.searchsorted(np.cumsum(w[order]) + 1e-12,.9),len(v)-1)])
def auc(a,b):
    return (rankdata(np.r_[a,b])[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
def rd(x):
    return round(float(x),6)
def run(src,out):
    out.mkdir(exist_ok=True,parents=True)
    rs=read(src); assert len(rs)
    data=defaultdict(dict)
    for x in rs:
        st=x['strategy']; k=int(x['k']); amp=int(float(x['amp']));key=(st,k,x['case'],amp); site=x['site']
        assert site not in data[key],(key,site)
        row=[float(x['review']),float(x['judge']),float(x['at_target']),float(x['truth_score'])]
        assert np.isfinite(row).all() and row[2] in [0,1],x
        data[key][site]=row
    arms=sorted({(s,k) for s,k,c,a in data},key=lambda p:(list(names).index(p[0]) if p[0] in names else 99,p[1]))
    cases=sorted({c for s,k,c,a in data});amps=sorted({a for s,k,c,a in data}); assert amps[0]==0 and len(amps)>1 and len(cases)>1
    first=('first',1)
    siteidx={c:sorted(data[*first,c,0]) for c in cases}
    assert all(set(data[s,k,c,a])==set(siteidx[c]) for s,k in arms for c in cases for a in amps)
    A={p:np.array([m[i] for i in siteidx[p[2]]]) for p,m in data.items()}
    del data
    for s,k in arms:
        if k==1 and s not in ['raw','first']:
            assert all(np.allclose(A[s,k,c,a],A[*first,c,a],rtol=1e-5,atol=1e-4) for c in cases for a in amps),s
    tfix={c:quantile90([A[*first,j,0][:,1] for j in cases if j!=c]) for c in cases}
    groups={};pcs={};detailed=[];stats=[]
    for s,k in arms:
        for a in amps:
            block=[]
            for c in cases:
                t0=tfix[c];ta=quantile90([A[s,k,j,0][:,1] for j in cases if j!=c])
                x=A[s,k,c,a];x0=A[s,k,c,0]
                def calc(t):
                    above=x[:,1]>t;match=x[:,2].astype(bool)
                    return above.mean(), (above & match).mean(), (above & ~match).mean()
                fr,fl,fw=calc(t0);mr,ml,mw=calc(ta)
                d={'case':c,'n':len(x),'fix_t':t0,'own_t':ta,'review':x[:,0].mean(),'judge':x[:,1].mean(),'target_score':x[:,3].mean(),'any':fr,'loc':fl,'wrong':fw,'own_any':mr,'own_loc':ml,'own_wrong':mw,'auc':auc(x[:,1],x0[:,1]) if a else .5,'site_gain':np.mean(x[:,3]-x0[:,3])}
                pcs[s,k,c,a]=d;block.append(d)
                detailed.append({'病例':c,'策略':s,'预算':k,'插入幅度HU':a,'位置数':len(x),'固定操作点阈值':rd(t0),'本方案等负担校准阈值':rd(ta),'图块有响应率_固定':rd(fr),'响应且距靶4毫米内比例_固定':rd(fl),'图块有响应率_单独校准':rd(mr),'响应且距靶4毫米内比例_单独校准':rd(ml),'评分者最大响应均值':rd(d['review']),'独立判别器最大响应均值':rd(d['judge'])})
            keys=[key for key in block[0] if key not in ['case','n']]
            v={key:float(np.mean([dv[key] for dv in block])) for key in keys}
            groups[s,k,a]=v
            stats.append({'策略':s,'说明':names.get(s,s),'预算':k,'插入幅度HU':a,'患者数':len(cases),'配对位置数':sum(q['n'] for q in block),'固定阈值_任一响应率':rd(v['any']),'固定阈值_响应且定位到靶率':rd(v['loc']),'固定阈值_有响应但错位率':rd(v['wrong']),'本方案校准_任一响应率':rd(v['own_any']),'本方案校准_响应且定位到靶率':rd(v['own_loc']),'评分者最大响应均值':rd(v['review']),'独立判别器最大响应均值':rd(v['judge']),'在受控位置的独立判别分均值':rd(v['target_score']),'对应同位置有无信号的靶点评分均差':rd(v['site_gain']),'每患者正负图块最大响应AUC均值':rd(v['auc'])})
    write(out/'重试预算汇总.csv',stats);write(out/'逐患者评估.csv',detailed)
    rng=np.random.default_rng(66277)
    resample=rng.integers(len(cases),size=(5000,len(cases)))
    diffs=[]; mc={}
    for s,t in [('best','random'),('feedback','random'),('feedback','sham'),('feedback','best'),('gated','random'),('gated','best')]:
        for end in [2,4]:
            if (s,end) not in arms or (t,end) not in arms:continue
            for a in amps:
                for key in ['review','judge','any','loc','own_any','own_loc','auc']:
                    if not a and key in ['auc','loc','own_loc']: continue
                    scale=100 if key in ['any','loc','own_loc','own_any'] else 1
                    dv=np.array([pcs[s,end,c,a][key]-pcs[t,end,c,a][key] for c in cases])*scale
                    # Patient-level paired bootstrap; frozen LOPO thresholds conditional on this pilot.
                    lb,ub=np.quantile(dv[resample].mean(axis=1),[.025,.975])
                    mc[s,t,end,a,key]=[dv.mean(),lb,ub]
                    diffs.append({'策略差':s+' − '+t,'预算':end,'插入幅度HU':a,'指标':key,'单位':'百分点' if scale==100 else '原尺度','患者等权平均配对差':rd(dv.mean()),'患者重采样2.5%':rd(lb),'患者重采样97.5%':rd(ub),'差值为正的病例数':sum(dv>1e-9),'病例数':len(cases)})
    write(out/'成对比较与患者不确定性.csv',diffs)
    fontfile=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if fontfile.exists():
        font_manager.fontManager.addfont(fontfile)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=fontfile).get_name()
    plt.rcParams['axes.unicode_minus']=False
    lines={'random':('#555555','o'),'best':('#c25616','s'),'gated':('#298997','^'),'feedback':('#5c3a9c','D'),'sham':('#39793d','x')}
    fig,axs=plt.subplots(1,3,figsize=(12,4.25))
    colors=dict(lines)
    for axis,a in zip(axs,[0,*amps[1:][:2]]):
        for s,(color,mark) in lines.items():
            ks=sorted([k for st,k in arms if st==s])
            if not ks:continue
            points=[100*groups[s,k,a]['loc' if a else 'any'] for k in ks]
            axis.plot(ks,points,color=color,linestyle='-' if s in ['random','feedback'] else '--',marker=mark,ms=5,lw=1.8,label=names[s])
        if ('raw',1,a) in groups:
            raw=groups['raw',1,a]['loc' if a else 'any']*100
            axis.axhline(raw,color='#858585',ls=':',lw=1.4,label='原始图块')
        axis.set_title('未插入：任意位置报阳' if not a else f'插入 −{a} HU：正确定位')
        axis.set_xticks([1,2,4]);axis.set_xlabel('每个图块的候选预算 K');axis.grid(alpha=.2)
        axis.set_ylim(bottom=0);axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=100,decimals=0))
    axs[0].set_ylabel('患者等权比例（固定阈值）')
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=6,loc='lower center',bbox_to_anchor=(.5,.00),frameon=False)
    fig.suptitle('低剂量 CT 配对图块：更多尝试是否改变独立判别结果？',fontsize=15)
    fig.tight_layout(rect=[0,.10,1,.94]);fig.savefig(out/'重试预算与独立判别.png',dpi=170);plt.close(fig)
    for s,k in arms:
        if k not in [1,4] or s not in ['first','raw','random','best','feedback','gated']:continue
        print(s,k,'null/positive (fixed/relative)',[(a,rd(groups[s,k,a]['loc' if a else 'any']),rd(groups[s,k,a]['own_loc' if a else 'own_any'])) for a in amps])
    lines=['本表按患者等权。使用每位患者以外病例未插入图块的首版独立评分90%分位数定阈，以严格大于判断。正确定位要求独立判别器最大响应超过阈值且距插入位置不超过4 mm。未插入侧的终点是图块任意位置越阈；不是整例临床误报率。','本方案校准栏对各方案的其他患者阴性图块各定阈；10%是校准目标，留出病例实际比例不必正好10%。AUC按病例计算、患者等权、不强制定位。位置相同有/无信号合成图共享背景，不计作独立患者。','差值95%区间对现有留一阈值条件化，用5000次患者整簇有放回重采样计算，是探索性不确定度。患者极少时差为0不意味着等效。真实图像临床病灶是否正常需额外资料。','K=4 相对于相同计算预算的随机选版；固定与各自校准的操作点均报告。']
    for (s,t,k,a,key),v in mc.items():
        if t in ['best','random','sham'] and s in ['feedback','best'] and k==4 and ((not a and key=='any') or (a and key in ['loc','own_loc'])):lines.append(f'{s}−{t}, 幅度 {a}, {key}: {v[0]:+.2f} 个百分点 [患者重采样 {v[1]:+.2f}, {v[2]:+.2f}]')
    (out/'判别与预算评估说明.txt').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else R/'candidate_scores.csv',Path(sys.argv[2]) if len(sys.argv)>2 else R)
