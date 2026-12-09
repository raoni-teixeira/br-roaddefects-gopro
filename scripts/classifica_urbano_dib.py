"""Classifica cada frame do pacote DiB como urbano/rodovia/noite/fora-da-pista (CLIP zero-shot).
    .venv_detr/bin/python scripts/classifica_urbano_dib.py
Saída: runs/dib/urbano/clip.csv"""
import csv
from pathlib import Path
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/dib/BR-RoadDefects-GoPro-v1"
P = {"rodovia": "a photo of a rural highway with fields or vegetation on the roadside",
     "urbano": "a photo of a city street with buildings, shops and houses along the road",
     "noite": "a photo of a road at night",
     "fora": "a photo of the inside of a car or a garage"}
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(dev).eval().half()
pr = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
with torch.no_grad():
    ti = pr(text=list(P.values()), return_tensors="pt", padding=True).to(dev)
    t = m.text_projection(m.text_model(**ti).pooler_output)
    t = t / t.norm(dim=-1, keepdim=True)
meta = list(csv.DictReader(open(D / "metadata.csv")))
out = csv.writer(open(ROOT / "runs/dib/urbano/clip.csv", "w", newline=""))
out.writerow(["image_id", "split", "recording", "campaign", *P])
for i in range(0, len(meta), 64):
    b = meta[i:i + 64]
    ims = [Image.open(D / f"images/{x['split']}/{x['image_id']}.jpg").convert("RGB").reduce(2) for x in b]
    with torch.no_grad():
        pv = pr(images=ims, return_tensors="pt")["pixel_values"].to(dev).half()
        v = m.visual_projection(m.vision_model(pixel_values=pv).pooler_output)
        v = v / v.norm(dim=-1, keepdim=True)
        p = (100 * v @ t.T).softmax(-1).float().cpu().numpy()
    for x, q in zip(b, p):
        out.writerow([x["image_id"], x["split"], x["recording"], x["campaign"], *[round(float(z), 3) for z in q]])
    print(i, flush=True)
