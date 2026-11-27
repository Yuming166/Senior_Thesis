"""Independent numerical check of training membership, PCA, fitted readout and OOF predictions."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit


root = Path(__file__).resolve().parents[1]
data = root.parent


def csv_rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligible(point, reference):
    if point['pid'] != reference['case']:
        return False
    dx = float(point['x']) - float(reference['x'])
    dy = float(point['y']) - float(reference['y'])
    dz = abs(float(point['slice_z_mm']) - float(reference['z_mm']))
    radius = float(reference['radius'])
    return np.hypot(dx,dy)<=radius and dz<=np.clip(radius*float(reference['sx']),3,8)


def main():
    heads = root / 'heads'
    oof = csv_rows(heads/'oof.csv')
    manifest = json.loads((heads/'frozen.json').read_text())
    for name, sha in manifest['files'].items():
        assert digest(heads/name)==sha
    with np.load(root/'features/embeddings.npz', allow_pickle=False) as z:
        candidate_vectors = dict(zip(z['candidate_ids'].astype(str),z['X'].astype('float64'),strict=True))
    with np.load(root/'training_sites/embeddings.npz', allow_pickle=False) as z:
        reference_vectors = dict(zip(z['site_ids'].astype(str),z['X'].astype('float64'),strict=True))
    original = csv_rows(data/'atlasnet-ld-blind-v1/candidates/primary.csv')
    marks = csv_rows(data/'blind-astra-v1/results/reference.csv')
    foldlog = json.loads((heads/'folds.json').read_text())
    patients = {r['pid'] for r in original}
    assert len(patients)==len(foldlog)==10 and len(oof)==len(candidate_vectors)==50
    assert set(reference_vectors)=={g['lesion'] for g in marks} and len(marks)==31
    checks=[]
    for fold in foldlog:
        held = fold['held_out_pid']
        train = [p for p in original if p['pid']!=held]
        sites = [g for g in marks if g['case']!=held]
        assert len(train)==45 and set(fold['training_pids'])==patients-{held}
        target = {p['candidate_id'] for p in train if any(eligible(p,g) for g in sites)}
        assert target==set(fold['train_eligible_candidate_ids'])
        assert {p['candidate_id'] for p in train}==set(fold['train_candidate_ids'])
        assert {g['lesion'] for g in sites}==set(fold['train_site_ids'])
        x = np.stack([candidate_vectors[p['candidate_id']] for p in train]+[reference_vectors[g['lesion']] for g in sites])
        y = np.array([int(p['candidate_id'] in target) for p in train]+[1]*len(sites))
        with np.load(heads/fold['model_file'],allow_pickle=False) as fit:
            np.testing.assert_allclose(x.mean(axis=0),fit['scaler_mean'],rtol=1e-9,atol=1e-11)
            np.testing.assert_allclose(x.var(axis=0),fit['scaler_variance'],rtol=1e-8,atol=1e-11)
            centered = (x-fit['scaler_mean'])/fit['scaler_scale']-fit['pca_mean']
            eigenvalues = np.linalg.eigvalsh(centered@centered.T/(len(y)-1))[::-1][:8]
            np.testing.assert_allclose(eigenvalues,fit['pca_variance'],rtol=1e-8,atol=1e-8)
            axes = fit['pca_components']
            np.testing.assert_allclose(axes@axes.T,np.eye(8),atol=1e-10)
            coords = centered@axes.T
            coef, intercept = fit['coef'].ravel(), fit['intercept'][0]
            weights = len(y)/(2*np.bincount(y)[y])
            residual = weights*(expit(coords@coef+intercept)-y)
            grad = np.r_[coords.T@residual+coef,residual.sum()]
            objective_error = float(abs(grad).max()/len(y))
            assert objective_error<1e-5, (held,objective_error)
            test = [r for r in oof if r['pid']==held]
            assert len(test)==5 and {r['candidate_id'] for r in test}==set(fold['scored_held_out_candidate_ids'])
            z = np.stack([candidate_vectors[r['candidate_id']] for r in test])
            pcs = ((z-fit['scaler_mean'])/fit['scaler_scale']-fit['pca_mean'])@axes.T
            p = expit(pcs@coef+intercept)
            expected = [float(r['head_score']) for r in test]
            np.testing.assert_allclose(p,expected,atol=1e-11,rtol=1e-10)
            checks.append(dict(held_out=held,train_points=len(train),train_ref_centers=len(sites),
                               train_eligible=len(target),test_points=len(test),
                               max_score_delta=float(np.max(np.abs(p-expected))),
                               fit_objective_gradient_per_sample=objective_error))
    out = Path(__file__).with_name('核验记录.json')
    out.write_text(json.dumps(dict(folds=checks,head_manifest=digest(heads/'frozen.json')), indent=2)+'\n')
    print('Verified fitted parameters and 50 OOF scores for ten held-out patients.')


if __name__ == '__main__':
    main()
