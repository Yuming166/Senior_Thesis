"""Freeze screenshot-resolved clinical locations independently of model outputs."""
import argparse
from collections import defaultdict
from zipfile import ZipFile

from shared_common import OUT,TCIA,cohorts,csv_rows,locate,protocol,read,save,write_rows
from tcia_index import ARCHIVE
from tcia_localize import cv2,localize


def run(group):
    protocol()
    groups=cohorts()
    members=set(groups[group])
    clinical=defaultdict(list)
    for lesion in csv_rows(TCIA/"results/37例逐灶临床标注关联.csv"):
        if lesion["case"] in members:
            clinical[lesion["case"]].append(lesion)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(239)
    cv2.ocl.setUseOpenCL(False)
    with ZipFile(ARCHIVE) as zip_:
        output={}
        for case in sorted(members):
            items=clinical[case]
            if not items:
                output[case]=dict(annotated=0,verified=0,label_status="unknown_without_workbook_rows")
                continue
            old=TCIA/"results"/(case+"_截图定位核验.csv")
            target=OUT/"results"/(case+"_geometry.csv")
            if target.is_file():
                records=csv_rows(target)
            elif old.is_file():
                records=csv_rows(old)
                write_rows(target,records)
            else:
                try:
                    path=locate(case)
                except FileNotFoundError:
                    output[case]=dict(annotated=len(items),verified=0,label_status="paired_images_not_available")
                    continue
                records=localize(items,zip_,path)
                write_rows(target,records)
            n=sum(str(r["matched"])=="True" for r in records)
            positive=sum(str(r["matched"])=="True" and r["diagnosis"]=="Cancer (metastasis)" for r in records)
            output[case]=dict(annotated=len(items),verified=n,metastases_verified=positive)
            save(OUT/"admin"/(group+"_geometry.json"),output)
    save(OUT/"admin"/(group+"_geometry.json"),output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("train","validation"))
    run(p.parse_args().group)
