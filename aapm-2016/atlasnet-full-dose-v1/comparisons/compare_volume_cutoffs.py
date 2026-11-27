"""Use frozen segmentation candidates, ranked by component volume, and the original one-to-one matcher."""
import csv
import hashlib
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(DATA / 'blind-astra-v1/code'))
from score import match


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def evaluate(rows, refs, cutoff):
    called = [r for r in rows if float(r['volume_mm3']) >= cutoff]
    detected = set(match(called, refs, None).values())
    return len(called) - len(detected), detected


def compare():
    refs = read(DATA / 'blind-astra-v1/results/reference.csv')
    assert len(refs) == len({r['lesion'] for r in refs}) == 31
    summary = []
    for kind, folder in [('低剂量', 'detectors-v1'), ('常规剂量', 'detectors-full-v1')]:
        source = DATA / folder
        n = len(list((source / 'ct').glob('L*.nii')))
        assert n == 10
        defaults = {r['model']:r for r in read(source / 'results/summary.csv')}
        for name in ('liver_lesions','liver_vessels','clip_universal'):
            path = source / 'runs' / name / 'candidates.csv'
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            assert checksum == path.with_suffix('.sha256').read_text().strip()
            rows = read(path)
            sizes = [float(c['volume_mm3']) for c in rows]
            assert all(math.isfinite(v) and v > 0 for v in sizes)
            curves = []
            for cutoff in sorted({math.inf, *sizes}, reverse=True):
                false, hits = evaluate(rows, refs, cutoff)
                curves.append((false, hits, cutoff))
            full_fp, full_hits, _ = curves[-1]
            assert (full_fp,len(full_hits)) == (int(defaults[name]['fp']),int(defaults[name]['tp']))
            fp = max(s[0] for s in curves if s[0] <= n)
            _, hits, cutoff = max((s for s in curves if s[0]==fp),key=lambda s:(len(s[1]),s[2]))
            summary.append({'模型':name, '剂量':kind, '病例数':n, '标注数':len(refs),
                            '达到恰好每例1误报':int(fp==n), '实际未匹配数':fp, '实际每例未匹配':fp/n,
                            '检出数':len(hits),'转移灶检出':sum(r['lesion'] in hits for r in refs if r['diagnosis']=='Cancer (metastasis)'),
                            '囊肿检出':sum(r['lesion'] in hits for r in refs if r['diagnosis']=='Benign cyst'),
                            '成分体积阈值_mm3':cutoff, '原工作点检出':len(full_hits), '原工作点未匹配':full_fp,
                            '检出病灶':'|'.join(sorted(hits)), '预存候选文件SHA256':checksum})
    path = HERE/'三模型按成分体积等误报对照.csv'
    with path.with_suffix('.tmp').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    path.with_suffix('.tmp').replace(path)
    for r in summary:
        print(r['模型'],r['剂量'],r['实际未匹配数'],r['检出数'],r['转移灶检出'],r['囊肿检出'])


if __name__=='__main__':
    compare()
