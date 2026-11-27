"""Select five officially marked training findings on three slices, before generating images."""
import csv
import io
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image
import pydicom
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'pilot'
ARCH = ROOT / 'archives'
# One slice per patient. Two of the slices contain two separately annotated findings.
CHOICES = {'L143': ('L143_52.TIF', [1, 2]), 'L192': ('L192_31.TIF', [4, 5]), 'L286': ('L286_40.TIF', [1])}
PROMPT = ('Edit the single supplied grayscale CT research image. Apply only mild, conservative noise reduction. '
          'Preserve the exact anatomy, structures, subtle densities, relative grayscale, window, pixel correspondence, '
          'field of view and square framing throughout the image. Leave uncertain detail unchanged. No added or removed '
          'features, sharpening, labels, arrows, lines, captions, cropping or panels. Return only the edited grayscale image.')
RETRY = ('Edit only this single grayscale CT research slice. Retry with substantially weaker noise reduction than the first edit; '
         'local light-dark differences already visible in the supplied input were attenuated before. Preserve those existing '
         'differences and the locations, local grayscale and texture of all structures. Leave uncertain areas as close to their input '
         'pixels as possible. Keep exact framing and geometry. Do not draw, label, add, or remove features. Return one grayscale image only.')

def parse_table(archive):
    member=next(n for n in archive.namelist() if n.lower().endswith('.xlsx'))
    with zipfile.ZipFile(io.BytesIO(archive.read(member))) as book:
        ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        strings=[''.join(e.itertext()) for e in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        result={}
        for row in ET.fromstring(book.read('xl/worksheets/sheet1.xml')).findall('.//s:row',ns):
            cells={}
            for cell in row.findall('s:c',ns):
                val=cell.find('s:v',ns)
                if val is not None:
                    cells[re.sub(r'\d+','',cell.get('r'))]=strings[int(val.text)] if cell.get('t')=='s' else val.text
            if cells.get('B','').startswith('R '):
                _,r,_,x,y,screen_slice=cells['B'].split()
                result[cells['D']]=dict(case=cells['A'],lesion=cells['D'],dx=cells['C'],x=int(x),y=int(y),radius=float(r),official_slice=screen_slice)
        return result

def members(archive,case):
    names=[n for n in archive.namelist() if f'/{case}/' in n and n.endswith('.IMA')]
    return {int(re.search(r'\.CT\.\d+\.(\d+)\.',name)[1]):name for name in names}

def dicom(archive,name):
    return pydicom.dcmread(io.BytesIO(archive.read(name)))

def hu(d):
    return np.asarray(d.pixel_array,dtype=float)*float(d.RescaleSlope)+float(d.RescaleIntercept)

def as_display(d):
    return Image.fromarray(np.rint(np.clip((hu(d)+20)/180,0,1)*255).astype('uint8'))

def main():
    OUT.mkdir(exist_ok=True)
    records=[]
    with zipfile.ZipFile(ARCH/'train-labels.zip') as labels, zipfile.ZipFile(ARCH/'train-full.zip') as full, zipfile.ZipFile(ARCH/'train-quarter.zip') as low:
        table=parse_table(labels)
        for patient,(tiff,ids) in CHOICES.items():
            case_dir=OUT/patient
            case_dir.mkdir(exist_ok=True)
            rois=[table[f'{patient}_{i}'] for i in ids]
            image=Image.open(io.BytesIO(labels.read('TrainingScreenShots/'+tiff))).convert('RGB')
            # The display-to-DICOM mapping was calibrated on the L286 localizer. Verify
            # both red outlines and image correlation independently on every additional case.
            rgb=np.array(image,dtype='float32')
            red=(rgb[:,:,0]>rgb[:,:,1]+60)&(rgb[:,:,0]>rgb[:,:,2]+60)
            red_y,red_x=np.nonzero(red)
            y,x=np.mgrid[70:435:5,50:475:5]
            for roi in rois:
                r=roi['radius']
                rx,ry=205.44+1.742*roi['x'],6.45+1.742*roi['y']
                rad=np.hypot(red_x-rx,red_y-ry)
                assert np.count_nonzero(np.abs(rad-r*1.742)<3.5)>=max(8,r*0.8), (patient,roi['lesion'],'red circle missing')
            pix=map_coordinates(np.asarray(image.convert('L'),float),[6.45+1.742*y,205.44+1.742*x],order=1).ravel()
            full_names=members(full,patient)
            low_names=members(low,patient)
            scores=[]
            for idx,name in full_names.items():
                d=dicom(full,name)
                a=np.clip(hu(d)[y,x],-150,250).ravel()
                if np.std(a)>0:scores.append((np.corrcoef(pix,a)[0,1],idx))
            scores.sort(reverse=True)
            corr,idx=scores[0]
            assert corr>0.95 and corr-scores[1][0]>0.001,(patient,scores[:3])
            fd=dicom(full,full_names[idx]);qd=dicom(low,low_names[idx])
            for key in ('Rows','Columns','PixelSpacing','ImageOrientationPatient','ImagePositionPatient','SliceThickness','ConvolutionKernel'):
                assert getattr(fd,key)==getattr(qd,key), (patient,key)
            as_display(fd).save(case_dir/'reference.png');as_display(qd).save(case_dir/'input.png')
            for roi in rois:
                records.append(dict(**roi,instance=idx,z_mm=float(fd.ImagePositionPatient[2]),pixel_mm=float(fd.PixelSpacing[0]),localizer=tiff,match_ncc=round(float(corr),6),next_ncc=round(scores[1][0],6)))
            print(patient,'instance',idx,'correlations',scores[:2],flush=True)
    with (OUT/'selected.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    (OUT/'initial-prompt.txt').write_text(PROMPT+'\n')
    (OUT/'retry-prompt.txt').write_text(RETRY+'\n')
if __name__=='__main__':main()
