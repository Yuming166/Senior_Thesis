"""Use the original pilot's frozen reconstruction unchanged, then score registered pixels and HU."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
OLD = STUDY.parent / 'astra-gptimage-paired-pilot-v1'
ARMS = ('ref1', 'ref2', 'quant1', 'quant2')
LOCK = '01639968999f715487f6e84b2aa5e62bf0943702025f084077a5c167d519baf2'


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def write_table(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(temp,path)


def engine():
    pr = HERE / 'contrast_protocol.json'
    assert sha(pr) == LOCK
    lock = load(pr)
    base = OLD / 'reconstruction'
    assert sha(base / 'reconstruct.py') == lock['old_reconstruction_code_sha256']
    assert sha(base / 'protocol.json') == lock['old_reconstruction_QC_sha256']
    assert sha(STUDY / 'inputs/manifest.json') == lock['reference_geometry_source_sha256']
    spec = importlib.util.spec_from_file_location('original_pilot_reconstruction',base / 'reconstruct.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Protocol and all geometry functions stay bound to the locked pilot version.
    module.HERE, module.STUDY, module.ARMS = HERE, STUDY, ARMS
    return module


def region_stats(plane, disk, ring):
    im = plane.astype(np.float32)
    center, surround = (float(np.median(im[subset])) for subset in (disk, ring))
    hf = (im - nd.gaussian_filter(im, sigma=1))[ring]
    return center, surround, surround-center, float(1.4826*np.median(abs(hf-np.median(hf))))


def contrast(arm, qc, mod):
    m = load(STUDY / 'inputs/manifest.json')
    source = nib.load(m['source_nifti'])
    edit = nib.load(qc['volume'])
    mosaic = Image.open(m['image']).convert('L')
    with Image.open(STUDY/'outputs'/f'{arm}.png') as image:
        generated = image.convert('RGB')
    qw, qh = generated.size
    sx, sy = source.header.get_zooms()[:2]
    xx, yy = np.meshgrid(np.arange(512),np.arange(512))
    dist = np.hypot((xx-m['candidate']['x'])*sx,(yy-m['candidate']['y'])*sy)
    disk = dist <= 5
    ring = (dist>=14) & (dist<=19)
    rows=[]
    for tile,score in zip(m['panels'],qc['panels'],strict=True):
        z = tile['z_index']
        box = tuple(round(pos*(qw if i%2==0 else qh)/1024) for i,pos in enumerate(tile['bbox_xyxy']))
        rgb = generated.crop(box).resize((512,512),Image.Resampling.LANCZOS)
        original_gray=np.asarray(mosaic.crop(tuple(tile['bbox_xyxy'])))
        generated_gray = mod.shift_moving(np.asarray(rgb.convert('L')), score['moving_sample_dy_px'],score['moving_sample_dx_px'])
        original_hu = np.asarray(source.dataobj[:,:,z]).T
        edited_hu = np.asarray(edit.dataobj[:,:,z]).T
        inputs = {'native':(original_hu,edited_hu),'display':(original_gray,generated_gray)}
        row={'arm':arm,'instance':tile['dicom_instance'],'qc_pass':qc['arm_pass']}
        for units,(raw,adj) in inputs.items():
            for kind,panel in [('source',raw),('output',adj)]:
                center, surround, delta, hf = region_stats(panel,disk,ring)
                row.update({f'{units}_{kind}_center':center,f'{units}_{kind}_ring':surround,
                            f'{units}_{kind}_delta':delta,f'{units}_{kind}_hf':hf})
            delta = row[f'{units}_output_delta']
            orig = row[f'{units}_source_delta']
            row[f'{units}_signed_error']=delta-orig
            row[f'{units}_abs_error']=abs(delta-orig)
            row[f'{units}_retention_pct']=100.0*delta/orig
            row[f'{units}_in_90_110']=int(.90*orig<=delta<=1.10*orig)
        rows.append(row)
    return rows


def summarize(rows):
    result={'arm':rows[0]['arm'],'qc_pass':rows[0]['qc_pass']}
    for unit in ('native','display'):
        vals = lambda k: np.array([float(row[f'{unit}_{k}']) for row in rows])
        result[f'{unit}_mean_abs_error']=float(vals('abs_error').mean())
        result[f'{unit}_mean_signed_error']=float(vals('signed_error').mean())
        result[f'{unit}_median_output_delta']=float(np.median(vals('output_delta')))
        result[f'{unit}_median_source_delta']=float(np.median(vals('source_delta')))
        result[f'{unit}_mean_retention_pct']=float(vals('retention_pct').mean())
        result[f'{unit}_in_90_110_of_four']=int(vals('in_90_110').sum())
        result[f'{unit}_mean_ring_high_frequency_ratio']=float((vals('output_hf')/vals('source_hf')).mean())
    return result


def report(mod):
    all_rows = []
    summary = []
    for arm in ARMS:
        q = HERE/arm/'qc.json'
        if not q.exists():
            return
        arm_rows = contrast(arm,load(q),mod)
        all_rows.extend(arm_rows)
        summary.append(summarize(arm_rows))
    write_table(HERE/'四层对比度.csv', all_rows)
    write_table(HERE/'四次生成汇总.csv', summary)
    group=[]
    for prompt,names in [('原Astra提示',('ref1','ref2')),('定量约束提示',('quant1','quant2'))]:
        rep=[s for s in summary if s['arm'] in names]
        group.append(dict(prompt=prompt,renders=len(rep),pass_count=sum(s['qc_pass'] for s in rep),
                          **{k:float(np.mean([s[k] for s in rep])) for k in rep[0] if k not in ('arm','qc_pass')}))
    write_table(HERE/'两种提示两次平均.csv',group)
    print(json.dumps(group,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=(*ARMS,'self-test','report'))
    arm = parser.parse_args().arm
    mod = engine()
    if arm == 'self-test':
        q = mod.process(arm,True)
        mod.save_json(HERE/'identity_check.json',{'qc_pass':q['arm_pass'],'identical_to_source':True,'source_planes_checked':len(q['panels']),'contrast_protocol_sha256':LOCK})
    elif arm=='report':
        report(mod)
    else:
        q = mod.process(arm)
        print(arm,q['arm_pass'],q['volume'],flush=True)
        arm_rows = contrast(arm,q,mod)
        write_table(HERE/arm/'contrast.csv',arm_rows)
        print(summarize(arm_rows),flush=True)
        report(mod)
