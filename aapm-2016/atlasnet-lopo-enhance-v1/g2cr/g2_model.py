"""Load the authors' network without importing optional, unused competing models."""
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'upstream'
sys.path.insert(0, str(SOURCE))


def make_model():
    # These two imports are unused in the upstream FPN forward path. They
    # otherwise require OpenCV and introduce a circular import through model_utils.
    filename = SOURCE / 'src/model/fpn.py'
    source = filename.read_text()
    for line in ('from src.model.sobel import SobelFilter', 'from src.model import model_utils'):
        assert source.count(line) == 1
        source = source.replace(line, '')
    module = {'__name__': 'g2cr_fpn_upstream'}
    exec(compile(source, str(filename), 'exec'), module)
    cfg = yaml.safe_load((SOURCE / 'config/FPN.yaml').read_text())
    model = module['FPN'](**cfg['FPN'])
    return model
