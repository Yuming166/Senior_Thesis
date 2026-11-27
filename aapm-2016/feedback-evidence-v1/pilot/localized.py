from pilot import *

data=prepare()
cases=np.array([x[0] for x in data]);kind=np.array([x[2] for x in data]);located=np.array([x[3] for x in data]).astype(bool)
y=(kind=='two')&located
patients=sorted(set(cases));rows=[];per=[];summary=[]
for arm in ['center','matched','wrong']:
    X=np.stack([x[-1][arm] for x in data])
    all_prob=np.zeros(len(y))
    for fi,ca in enumerate(patients):
        calibration=[patients[(fi+1)%10],patients[(fi+2)%10]]
        test=cases==ca;cal=np.isin(cases,calibration);train=~(test|cal)
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=600,class_weight='balanced'))
        model.fit(X[train],y[train])
        p=model.predict_proba(X[test])[:,1];all_prob[test]=p
        cutoff=sorted(model.predict_proba(X[cal&(kind=='uninserted')])[:,1])[43]
        keep=p>cutoff;le=located[test];k=kind[test]
        row=dict(arm=arm,case=ca,all_auc=roc_auc_score(y[test],p),background=sum(keep&(k=='uninserted')),
                 two_any=sum(keep&(k=='two')),two_localized=sum(keep&le&(k=='two')),
                 y_dark_any=sum(keep&(k=='y_dark')),y_dark_localized=sum(keep&le&(k=='y_dark')),
                 one_any=sum(keep&(k=='one')),y_bright_any=sum(keep&(k=='y_bright')))
        per.append(row)
    cutoff=sorted(all_prob[kind=='uninserted'])[-25]
    scored=all_prob>cutoff
    assert sum(scored&(kind=='uninserted'))==24
    for z in per:
        if z['arm']!=arm:continue
        where=cases==z['case']
        for t in ['two','y_dark']:
            z[t+'_exact24_localized']=sum(scored&where&located&(kind==t))
    subset=[z for z in per if z['arm']==arm]
    summary.append({k:(arm if k=='arm' else np.mean([z[k] for z in subset]) if k=='all_auc' else np.sum([z[k] for z in subset])) for k in subset[0] if k!='case'})
write('定位监督逐例.csv',per);write('定位监督汇总.csv',summary)
bs=np.random.default_rng(32719).integers(0,10,(5000,10));diff=[]
for a,b in [('matched','center'),('matched','wrong')]:
    for key in ['all_auc','two_localized','y_dark_localized','background','two_exact24_localized','y_dark_exact24_localized']:
        left=[z[key] for z in per if z['arm']==a];right=[z[key] for z in per if z['arm']==b]
        d=np.subtract(left,right);dist=d[bs].mean(1);lo,hi=np.quantile(dist,[.025,.975])
        diff.append(dict(comparison=a+'-'+b,metric=key,mean_patient_difference=d.mean(),bootstrap_low=lo,bootstrap_high=hi))
write('定位监督区间.csv',diff)
