from math import hypot
import score as scoring

def main():
    refs = scoring.read(scoring.ds / 'blind-astra-v1/results/reference.csv')
    focus = {'L291_1', 'L291_3'}
    old_paths = {
        'raw': scoring.ds / 'detectors-v1/runs/liver_lesions/candidates.csv',
        'fusion': scoring.ds / 'three-slice-study-v1/runs/liver_lesions/locked_candidates.csv',
        'routine': scoring.ds / 'detectors-full-v1/runs/liver_lesions/candidates.csv'
    }
    paths = {**old_paths, **{p.parents[1].name: p for p in scoring.root.glob('*/pred/locked_candidates.csv')}}
    pair_rows = []
    depth_rows = []
    for arm, path in paths.items():
        candidates = scoring.read(path)
        indexed = {c['candidate']: c for c in candidates}
        for limit in [None, 3.0]:
            matches = scoring.sm.match(candidates, refs, limit)
            found = set(matches.values())
            depth_rows.append({'输入': arm, 'z容限': '预设' if limit is None else '3mm',
                               '总命中': len(found), '未匹配候选': len(candidates) - len(found),
                               'L291_1': int('L291_1' in found), 'L291_3': int('L291_3' in found)})
            if limit is not None:
                continue
            reverse = {mark: indexed[ident] for ident, mark in matches.items()}
            for ref in refs:
                if ref['lesion'] not in focus:
                    continue
                cand = reverse.get(ref['lesion'])
                tolerance = float(ref['radius']) * float(ref['sx'])
                pair_rows.append({
                    '输入': arm, '病灶': ref['lesion'], '匹配成分': cand['candidate'] if cand else '',
                    '成分体积mm3': cand['volume_mm3'] if cand else '',
                    '代表层中心平面误差mm': round(hypot(float(cand['x'])-float(ref['x']),
                                                       float(cand['y'])-float(ref['y']))*float(ref['sx']), 2) if cand else '',
                    '预测层减标注层mm': round(float(cand['z_mm'])-float(ref['z_mm']), 2) if cand else '',
                    'xy容限mm': round(tolerance, 2), 'z容限mm': round(max(3, min(8, tolerance)), 2)
                })
    scoring.write(scoring.out / 'L291配对定位误差.csv', pair_rows)
    scoring.write(scoring.out / '整例层间容限核对.csv', depth_rows)
if __name__ == '__main__':
    main()
