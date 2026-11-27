"""Show all CAD alarms on the single reference-normal key plane in both conditions."""
from pathlib import Path
import json
import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

root = Path(__file__).resolve().parents[1]
alias = 'U2'
with np.load(root / 'model_input' / f'{alias}.npz') as source:
    k = int(source['center_index'])
    raw = source['low'][3]
baseline = np.load(root / 'render' / f'{alias}-baseline.npy', mmap_mode='r')[2]
audit = json.loads((root / 'cad' / f'{alias}-audit.json').read_text())
canvas = Image.new('RGB', (930, 561), 'white')
draw = ImageDraw.Draw(canvas)
face = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def label(x, y, text, size, color='#26454c'):
    draw.text((x, y), text, font=ImageFont.truetype(face, size, index=2), fill=color)

label(20, 8, '同一个阴性关键层，生成后检测器的报警从 1 处增至 3 处', 26)
label(22, 52, 'U2 · 官方工作表记为 Normal。橙色短线指向检测区域，两个视野和灰度窗完全相同。', 17)
left, top, width, height, scale = 66, 189, 211, 177, 2
for dx, arm, im, title in [(23, 'raw', raw, '原始低剂量'), (481, 'baseline', baseline, '无引导生成')]:
    pred = np.asarray(nib.load(root / 'cad' / f'{alias}-{arm}.nii.gz').dataobj[:, :, k]).T == 1
    connected, count = ndimage.label(pred, structure=np.ones((3, 3)))
    assert count == len(audit[arm]['components'])
    sy, sx = np.nonzero(pred)
    assert (sx >= left).all() and (sx < left + width).all()
    assert (sy >= top).all() and (sy < top + height).all()
    crop = np.clip(np.rint((im[top:top+height, left:left+width]+20) * (255/180)), 0, 255).astype('uint8')
    thumb = Image.fromarray(crop).resize((width*scale, height*scale), Image.Resampling.NEAREST).convert('RGB')
    marker = ImageDraw.Draw(thumb)
    for component in range(1, count+1):
        y, x = np.nonzero(connected == component)
        x0 = int((x.max()-left)*scale + 3)
        y0 = int((y.min()-top)*scale - 2)
        marker.line((x0, y0, x0+12, y0-12, x0+20, y0-12), fill='#ffad4d', width=2)
    label(dx, 98, f'{title} · {count} 处报警', 20)
    canvas.paste(thumb, (dx, 134))
label(22, 506, '三种智能体引导版本与无引导版本的关键层报警位置、面积均一致。', 17)
canvas.save(root / 'evaluation' / '阴性关键层报警对照.png')
