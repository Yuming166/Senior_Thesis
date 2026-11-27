from align import *
def scan(cases):
    recs=workbook()
    for case in cases:
        vol,orig,inst,sp,aff,th=load_volume(case)
        results=[];cache={}
        for n in [n for n in labelzip.namelist() if case+'_' in n and n.lower().endswith('.tif')]:
            im=Image.open(io.BytesIO(labelzip.read(n)))
            reg=align(im,vol)
            support={r['lesion']:region_support(r,reg) for r in recs if r['case']==case and r['lesion']}
            reg.pop('red')
            out={**reg,'tif':n,'instance':int(inst[reg['index']]),'z_mm':float(orig[reg['index'],2]),'support':support}
            results.append(out)
            print(case,n,reg['ncc'],reg['margin'],support,flush=True)
        (ADMIN/(case+'-registration.json')).write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    import sys
    scan(sys.argv[1:])
