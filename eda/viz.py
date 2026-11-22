import sys, re, random
from pathlib import Path
from PIL import Image, ImageDraw

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(exist_ok=True)
random.seed(0)
vid = lambda st: re.sub(r'_(mp4|MOV|mov)-\d+$', '', re.sub(r'_jpg\.rf\..*', '', st))
by_cls = {c: [] for c in range(10)}
for s in ['valid', 'test', 'train']:
    for lab in (root/s/'labels').glob('*.txt'):
        if '(1)' in lab.stem: continue
        img = root/s/'images'/f'{lab.stem}.jpg'
        if not img.exists(): continue
        boxes = [list(map(float, l.split())) for l in lab.read_text().splitlines() if l.strip()]
        for c in {int(b[0]) for b in boxes}:
            by_cls[c].append((img, boxes, vid(lab.stem)))

N, T = 6, 260
for c, items in by_cls.items():
    random.shuffle(items)
    picked, vids = [], set()
    for it in items:  # one image per video for diversity
        if it[2] not in vids: picked.append(it); vids.add(it[2])
        if len(picked) == N: break
    sheet = Image.new('RGB', (T*N, T*2), 'white')
    for i, (img, boxes, _) in enumerate(picked):
        im = Image.open(img).convert('RGB'); W, H = im.size
        d = ImageDraw.Draw(im)
        tgt = [b for b in boxes if int(b[0]) == c]
        for k, x, y, w, h in boxes:
            col = 'red' if int(k) == c else 'yellow'
            d.rectangle([(x-w/2)*W, (y-h/2)*H, (x+w/2)*W, (y+h/2)*H], outline=col, width=3 if col == 'red' else 1)
        sheet.paste(im.resize((T, T)), (i*T, 0))
        _, x, y, w, h = max(tgt, key=lambda b: b[3]*b[4])  # zoom on largest target box
        pad = 0.15
        crop = Image.open(img).convert('RGB').crop((max(0, (x-w/2-pad*w)*W), max(0, (y-h/2-pad*h)*H),
                                                    min(W, (x+w/2+pad*w)*W), min(H, (y+h/2+pad*h)*H)))
        crop.thumbnail((T, T)); sheet.paste(crop, (i*T, T))
    ImageDraw.Draw(sheet).text((5, 5), f'class {c}  (n_img={len(items)})', fill='cyan')
    sheet.save(out/f'class_{c}.jpg', quality=85)
print({c: len(v) for c, v in by_cls.items()})
