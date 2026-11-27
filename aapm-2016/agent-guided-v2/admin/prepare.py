"""Administrative source alignment and separate export of anonymous low-dose data."""
from pathlib import Path
import csv,hashlib,io,json,re,zipfile
import xml.etree.ElementTree as ET
import nibabel as nib
import numpy as np
import pydicom
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parents[1]
ADMIN=ROOT/'admin'
ARCH=ROOT.parent/'archives'
labelzip=zipfile.ZipFile(ARCH/'test-labels.zip')
lowzip=zipfile.ZipFile(ARCH/'test-quarter.zip')
def workbook():
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    result=[]
    with zipfile.ZipFile(io.BytesIO(labelzip.read(next(n for n in labelzip.namelist() if n.endswith('.xlsx'))))) as book:
        st=[''.join(e.itertext()) for e in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        for row in ET.fromstring(book.read('xl/worksheets/sheet1.xml')).findall('.//s:row',ns):
            cells={}
            for cell in row.findall('s:c',ns):
                v=cell.find('s:v',ns)
                if v is not None:
                    cells[re.sub(r'\d+','',cell.get('r'))]=st[int(v.text)] if cell.get('t')=='s' else v.text
            if cells.get('A','').startswith('L'):
                tok=cells['B'].split()
                rec=dict(case=cells['A'],diagnosis=cells['C'],lesion=cells.get('D'),roi=cells['B'])
                if tok[0]=='R':
                    rec.update(radius=float(tok[1]),x=float(tok[3]),y=float(tok[4]),viewer_z=float(tok[5]),shape='circle')
                else:
                    contour=np.array(tok[3:],float).reshape(-1,2)
                    x,y=contour.T
                    # Equivalent circular radius and polygon area centroid for descriptive use.
                    cross=x*np.roll(y,-1)-np.roll(x,-1)*y
                    area=cross.sum()/2
                    rec.update(x=float(((x+np.roll(x,-1))*cross).sum()/(6*area)),y=float(((y+np.roll(y,-1))*cross).sum()/(6*area)),radius=float(np.sqrt(abs(area)/np.pi)),viewer_z=float(tok[1]),shape='polygon')
                result.append(rec)
    return result
def load_volume(case):
    entries=[]
    for n in lowzip.namelist():
        if not n.startswith(case+'/') or not n.endswith('.IMA'):continue
        d=pydicom.dcmread(io.BytesIO(lowzip.read(n)))
        o=np.array(d.ImagePositionPatient,float)
        orient=np.array(d.ImageOrientationPatient,float)
        spacing=np.array(d.PixelSpacing,float)[::-1]
        assert d.Rows==512 and d.Columns==512 and list(orient)==[1,0,0,0,1,0] and str(d.ConvolutionKernel).startswith('B30') and d.RescaleSlope==1 and d.RescaleIntercept==-1024
        arr=d.pixel_array.astype(np.int32)-1024
        assert arr.min()>=-32768 and arr.max()<=32767
        entries.append((o,int(d.InstanceNumber),arr.astype(np.int16),spacing,str(d.SeriesInstanceUID),float(d.SliceThickness),int(d.PixelPaddingValue) if 'PixelPaddingValue' in d else None))
    entries.sort(key=lambda e:e[0][2])
    origins=np.stack([e[0] for e in entries])
    step=np.diff(origins,axis=0)
    assert np.allclose(step,step[0],atol=0.002) and step[0,2]>0 and np.allclose(step[:,:2],0) and len({e[4] for e in entries})==1
    assert all(np.allclose(e[3],entries[0][3]) for e in entries) and len({e[1] for e in entries})==len(entries)
    affine=np.diag([entries[0][3][0],entries[0][3][1],step[0,2],1])
    affine[:3,3]=origins[0]
    affine=np.diag([-1.,-1.,1.,1.])@affine
    return np.stack([e[2] for e in entries]),origins,np.array([e[1] for e in entries]),entries[0][3],affine,entries[0][5]
def region_support(rec,reg):
    red=reg['red']; ox,oy,scale=[reg[k] for k in ['ox','oy','scale']]
    if rec['shape']=='circle':
        th=np.linspace(0,2*np.pi,72,endpoint=False)
        x=rec['x']+rec['radius']*np.cos(th); y=rec['y']+rec['radius']*np.sin(th)
    else:
        x,y=np.array(rec['roi'].split()[3:],float).reshape(-1,2).T
    from scipy.ndimage import distance_transform_edt
    dis=map_coordinates(distance_transform_edt(~red),[oy+scale*y,ox+scale*x],order=1)
    return float(np.mean(dis<=3.5))
