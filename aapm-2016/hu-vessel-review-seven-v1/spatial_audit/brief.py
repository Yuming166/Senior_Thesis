from common import OUT,Vessels,coords,parse_tuple,hypotheses,read,write,locked
def run():
    locked()
    v=Vessels('L291')
    ext=read(OUT/'屏蔽前后极值与官方标记.csv')
    prior=[r for r in read(OUT/'上轮盲读种子与本轮血管覆盖.csv') if r['old_primary']=='1']
    groups=[('上轮盲读主查',r['seed'].upper(),r['relative_zyx']) for r in prior]
    for lid in ['L291_3','L291_1']:
        r=min((r for r in ext if r['eligible_after']=='True' and r['official']==lid),key=lambda t:float(t['d3_mm']))
        groups.append(('事后最近保留极值',lid,r['relative_zyx']))
    rows=[]
    for category,name,offset in groups:
        pos=coords('L291','L291_3')+parse_tuple(offset)[::-1]
        prob=v.sample(pos)
        geom=hypotheses(pos,pos,v.spacing)[:2]
        rows.append({'来源':category,'对应端点或标记':name,'相对层行列':offset,
            '距L291_3中心_mm':geom[0]['dist3_mm'],'距L291_1中心_mm':geom[1]['dist3_mm'],
            '位于L291_3宽容差内':geom[0]['within'],'位于L291_1宽容差内':geom[1]['within'],
            '独立血管模型软分数':prob['vessel_probability'],'处于硬掩膜':prob['hard_at_point'],'距硬掩膜_mm':prob['dist_to_nearest_mask_voxel_mm'],
            '三毫米球硬掩膜数':prob['mask_n_sphere3'],'三毫米球体素数':prob['n_sphere3'],'本轮盲提名端点':0})
    write('L291新旧极值与官方中心简表.csv',rows)
if __name__=='__main__':run()
