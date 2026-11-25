"""Predict one image: native-resolution mask, overlay and visible leaf-area severity."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from akseverity.common import write_json
from akseverity.data import letterbox, tensor_image
from akseverity.models import build_model
from akseverity.evaluation import autocast_context, original_logits
from akseverity.metrics import severity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError('Choose a new prediction output directory.')
    ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    device = torch.device(a.device)
    model = build_model(ckpt['model_name'], False, ckpt['architecture']).to(device).eval()
    model.load_state_dict(ckpt['model_state'])
    with Image.open(a.image) as im:
        source = im.convert('RGB')
    image, _, box = letterbox(source, None, ckpt['config']['image_size'])
    with torch.inference_mode(), autocast_context(device, ckpt['config']['amp']):
        output = model(tensor_image(image)[None].to(device))[0]
    a.out.mkdir(parents=True)
    if ckpt['model_name'] == 'regressor_r34':
        value = float(output.float().cpu()) * 100
        valid = bool(np.isfinite(value))
        leaf_detected = None  # A direct regressor cannot verify leaf presence.
    else:
        logits = original_logits(output, {'box': box, 'original_shape': (source.height, source.width)})
        mask = logits.argmax(0).cpu().numpy().astype(np.uint8)
        value = severity(mask); valid = bool(np.isfinite(value))
        leaf_detected = valid
        Image.fromarray(mask).save(a.out / 'mask.png')
        rgb = np.asarray(source).copy()
        palette = np.array([[0, 0, 0], [40, 190, 70], [240, 45, 45]], np.uint8)
        fg = mask > 0
        rgb[fg] = (.6 * rgb[fg] + .4 * palette[mask[fg]]).astype(np.uint8)
        Image.fromarray(rgb).save(a.out / 'overlay.png')
    write_json(a.out / 'prediction.json', dict(severity_percent=value, valid_estimate=valid,
        valid_leaf_detected=leaf_detected,
        model=ckpt['model_name'], checkpoint=str(a.checkpoint),
        interpretation='Visible annotated-style leaf area affected; not whole-plant severity or hidden tissue.',
        warning=('Direct regression does not detect whether a leaf is present.' if leaf_detected is None else
                 None if valid else 'No leaf predicted: severity unavailable, not zero.')))
    print(f'Severity: {value:.2f}%' if valid else 'No leaf predicted; severity unavailable.')


if __name__ == '__main__':
    main()
