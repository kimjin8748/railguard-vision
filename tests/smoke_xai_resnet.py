"""D2 smoke check: src/xai.py on real patches_v2 crops with an ImageNet ResNet-50 (no rail head yet,
so we explain the ImageNet top-1 class: this checks the pipeline, runtime and map shape, not rail XAI).

Usage: python tests/smoke_xai_resnet.py <repo> <dataset_root> <patches_v2.csv> <out.png>
Needs torch, torchvision, pillow. Writes a sheet of 6 test patches (one per class): patch | overlay + boxes."""
import csv, sys, time
from pathlib import Path
import torch, torchvision
from PIL import Image, ImageDraw

repo, data_root, patches_csv, out_png = map(Path, sys.argv[1:5])
sys.path.insert(0, str(repo / 'src'))
from xai import parse_boxes, scale_boxes, class_prob, occlusion_map, pointing_hit, pointing_game

rows = [r for r in csv.DictReader(open(patches_csv, encoding='utf-8'))
        if r['split'] == 'test' and r['pure'] == '1' and r['copy'] == '0' and r['label'] != 'normal'
        and float(r['occupancy']) < 0.5]
picked, seen = [], set()
for r in rows:
    if r['label'] not in seen:
        picked.append(r); seen.add(r['label'])
    if len(picked) == 6:
        break

w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
model = torchvision.models.resnet50(weights=w).eval()
mean, std = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
torch.set_num_threads(8)

tiles, results = [], []
for r in picked:
    x0, y0, s = int(r['crop_x']), int(r['crop_y']), int(r['crop_size'])
    img = Image.open(data_root / r['image_path']).convert('RGB').crop((x0, y0, x0 + s, y0 + s)).resize((224, 224))
    x = (torchvision.transforms.functional.to_tensor(img) - mean) / std
    with torch.no_grad():
        top1 = int(model(x[None]).argmax())
    t = time.time()
    heat = occlusion_map(class_prob(model, top1), x)
    dt = time.time() - t
    boxes = scale_boxes(parse_boxes(r['boxes_in_crop']), s, 224)
    cls = boxes[0][0]
    hit = pointing_hit(heat, boxes, cls)
    results.append((r['label'], float(r['occupancy']), hit))
    print(f"{r['label']:17} occ={float(r['occupancy']):.2f} top1={w.meta['categories'][top1][:20]:20} "
          f"heat[min,max]=[{heat.min():.3f},{heat.max():.3f}] hit={hit} {dt:.1f}s")
    h = (heat - heat.min()) / (heat.max() - heat.min() + 1e-9)
    red = Image.fromarray((h * 255).byte().numpy(), 'L')
    over = Image.blend(img, Image.merge('RGB', (red, Image.new('L', red.size), Image.new('L', red.size))), 0.45)
    for im in (img, over):
        d = ImageDraw.Draw(im)
        for _, a, b, c, e in boxes:
            d.rectangle([a, b, c, e], outline='yellow', width=2)
    pair = Image.new('RGB', (448, 244), 'white'); pair.paste(img, (0, 20)); pair.paste(over, (224, 20))
    ImageDraw.Draw(pair).text((4, 4), f"{r['label']}  occ={float(r['occupancy']):.2f}  hit={hit}", fill='black')
    tiles.append(pair)

sheet = Image.new('RGB', (896, 244 * ((len(tiles) + 1) // 2)), 'white')
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % 2) * 448, (i // 2) * 244))
sheet.save(out_png)
print(pointing_game(results))
