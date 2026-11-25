from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset, DataLoader
from akseverity.common import resolve_path, digest

MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)


def read_manifest(path, verify_files=False):
    df = pd.read_csv(path, dtype={'phash': str})
    required = {'sample_id', 'dataset', 'disease', 'image', 'mask', 'group', 'fold', 'gt_severity',
                'image_sha256', 'mask_sha256', 'pixel_sha256'}
    if not required.issubset(df.columns) or df.sample_id.duplicated().any():
        raise ValueError('Invalid manifest schema or duplicate sample IDs.')
    if not (df.groupby('group').fold.nunique() == 1).all():
        raise ValueError('A duplicate/source group crosses folds.')
    for _, row in df.iterrows():
        for field in ['image', 'mask']:
            path = resolve_path(row[field])
            if not path.is_file():
                raise FileNotFoundError(path)
            if verify_files and digest(path) != row[field + '_sha256']:
                raise ValueError(f'File changed since preparation: {path}')
    return df


def split_frame(df, dataset, fold):
    selected = df if dataset == 'all' else df[df.dataset == dataset]
    if selected.empty:
        raise ValueError(f'Dataset absent: {dataset}')
    nfolds = int(df.fold.max()) + 1
    if not 0 <= fold < nfolds:
        raise ValueError(f'Invalid fold {fold}; choose 0..{nfolds - 1}')
    val_fold = (fold + 1) % nfolds
    train = selected[~selected.fold.isin([fold, val_fold])].copy()
    val = selected[selected.fold == val_fold].copy()
    test = selected[selected.fold == fold].copy()
    for a, b in [(train, val), (train, test), (val, test)]:
        if set(a.group) & set(b.group):
            raise ValueError('Source groups overlap between partitions.')
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError('Empty partition.')
    return train, val, test


def letterbox(image, mask, size):
    w, h = image.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - nw) // 2, (size - nh) // 2
    resized = image.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (size, size), (0, 0, 0)); canvas.paste(resized, (left, top))
    y = np.full((size, size), 255, dtype=np.uint8)
    if mask is not None:
        scaled_mask = np.asarray(Image.fromarray(mask).resize((nw, nh), Image.Resampling.NEAREST))
        y[top:top + nh, left:left + nw] = scaled_mask
    else:
        y[top:top + nh, left:left + nw] = 0
    return canvas, y, (top, left, nh, nw)


def tensor_image(image):
    arr = np.asarray(image, np.float32) / 255.
    return torch.from_numpy(((arr - MEAN) / STD).transpose(2, 0, 1).copy())


class LeafDataset(Dataset):
    def __init__(self, frame, size=640, training=False, seed=42):
        self.frame = frame.reset_index(drop=True)
        self.size, self.training, self.seed, self.epoch = size, training, seed, 0

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(resolve_path(row.image)) as im:
            image = im.convert('RGB')
        with Image.open(resolve_path(row['mask'])) as im:
            original_mask = np.asarray(im).copy()
        image, mask, box = letterbox(image, original_mask, self.size)
        if self.training:
            # Stateless per-sample/epoch augmentation: independent of worker ordering.
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            arr = np.asarray(image)
            if rng.random() < .5:
                arr, mask = arr[:, ::-1], mask[:, ::-1]
            if rng.random() < .2:
                arr, mask = arr[::-1], mask[::-1]
            k = int(rng.integers(0, 4))
            arr, mask = np.rot90(arr, k), np.rot90(mask, k)
            image = Image.fromarray(np.ascontiguousarray(arr))
            if rng.random() < .5:
                image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(.85, 1.15)))
                image = ImageEnhance.Contrast(image).enhance(float(rng.uniform(.85, 1.15)))
            # No crops/cutouts: original image severity remains a valid regression target.
        meta = row.to_dict()
        meta['box'] = box
        meta['original_shape'] = original_mask.shape
        return tensor_image(image), torch.from_numpy(mask.copy()).long(), meta


def collate(batch):
    images, masks, metadata = zip(*batch)
    return torch.stack(images), torch.stack(masks), list(metadata)


def make_loader(frame, cfg, training=False, seed=42):
    ds = LeafDataset(frame, cfg['image_size'], training, seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=training,
        num_workers=cfg['workers'], pin_memory=torch.cuda.is_available(),
        collate_fn=collate, generator=generator, persistent_workers=False,
        drop_last=training)  # avoids singleton BatchNorm batches; shuffle each epoch
    if len(loader) == 0:
        raise ValueError('Training set smaller than batch size.')
    return loader
