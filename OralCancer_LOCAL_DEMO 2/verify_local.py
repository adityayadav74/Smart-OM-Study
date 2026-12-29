"""Checks model and inference; outputs are not medical accuracy validation."""
from pathlib import Path
from PIL import Image
from oral_open_set_pipeline import load_demo, demo_predict_image
root=Path(__file__).resolve().parent
b=load_demo(root/'smart_four_class',device='cpu')
assert len(b[2]) == 4
p,m=demo_predict_image(Image.new('RGB',(256,256),(127,127,127)),b)
assert len(p)==4 and abs(sum(p.values())-1) < 1e-4
print('PASS: checkpoint loaded and 4 classification scores produced')
print('NOTE: A synthetic smoke test is NOT evidence of clinical accuracy.')
