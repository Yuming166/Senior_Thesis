"""Display all prespecified raw-dose misses, including all unresolved locations."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

out=Path(__file__).resolve().parent
with (out/'逐病灶归因.csv').open(encoding='utf-8-sig') as f:
    rows=[r for r in csv.DictReader(f) if int(r['unenhanced_low_miss'])]
assert len(rows)==17
rows.sort(key=lambda r:(-int(r['routine_recoverable']),r['lesion']))
im=Image.new('RGB',(1120,870),'white')
draw=ImageDraw.Draw(im)
face='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def text(x,y,s,size,color='#213c43'):
    draw.text((x,y),s,font=ImageFont.truetype(face,size,index=2),fill=color)
text(24,12,'原始低剂量漏检的 17 处病灶，逐阶段对照',29)
text(24,61,'前 7 处可在常规剂量检出。每一行对应一处官方标注，检测列均取三个冻结模型的并集。',18)
for x,txt in [(24,'病灶'),(172,'常规剂量检出'),(343,'低剂量候选提名'),(562,'保护覆盖中心'),(723,'无引导检出'),(912,'有引导检出')]:
    text(x,104,txt,19)
for idx,row in enumerate(rows):
    y=143+idx*38
    if idx==7:draw.line((22,y-3,1095,y-3),fill='#739197',width=2)
    if idx%2==0:draw.rectangle((22,y,1094,y+34),fill='#f3f6f6')
    text(28,y+1,row['lesion'],18)
    for x,field in [(213,'routine'),(402,'proposed'),(615,'actions_on_center'),(765,'baseline'),(955,'guided')]:
        hit=bool(row[field])
        value=('强' if 'protect' in row[field] else '弱') if field=='actions_on_center' and hit else ('是' if hit else '—')
        text(x,y+1,value,19,'#00695e' if hit else '#75818a')
text(24,815,'候选提名按既有三维容差进行一对一匹配。保护覆盖按关键层中心是否落入实际指令半径统计。',16)
im.save(out/'17处原漏检逐灶对照.png')
