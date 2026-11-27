from pilot import *

data = prepare()
new = []
for case, site, cond, found, orig in data:
    v = orig['matched']
    assert len(v)==27
    end_idx=[10,11,12,13,14,15,22,23,26]
    conn_idx=[16,17,18,19,20,21,24,25]
    new.append((case,site,cond,found,dict(orig,endpoint=np.r_[v[:10],v[end_idx]],
                                          connectivity=np.r_[v[:10],v[conn_idx]])))
evaluate(new, arms=['center','endpoint','connectivity','matched'],
         contrasts=[('endpoint','center'),('connectivity','center'),('matched','endpoint'),('matched','connectivity')],
         prefix='次要')
