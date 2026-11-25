"""Download public archives with validation, staging, and no embedded credentials."""
import argparse
import shutil
import stat
import time
import urllib.request
import zipfile
from pathlib import Path
from akseverity.common import ROOT, digest, write_json

DATASETS = {
    'pds': {
        'page': 'https://www.kaggle.com/datasets/alexzcheny/testdataset',
        'url': 'https://www.kaggle.com/api/v1/datasets/download/alexzcheny/testdataset?datasetVersionNumber=7',
        'sha256_expected': '1abc89f8c8f47ed3e68dfb4ffa911fb752ecb5433daa340445ea4f01d0a21c9a',
        'paper': 'https://doi.org/10.3390/agriculture15060583',
    },
    'rice': {
        'page': 'https://www.kaggle.com/datasets/slygirl/rice-leaf-disease-with-segmentation-labels',
        'url': 'https://www.kaggle.com/api/v1/datasets/download/slygirl/rice-leaf-disease-with-segmentation-labels?datasetVersionNumber=1',
        'sha256_expected': '3a4512940e824e676bc2a7db7775ee287a5b08c55675383e3a7c6118ae7a5ddc',
        'paper': 'https://doi.org/10.3390/plants11223174',
    },
    'plantseg': {
        'page': 'https://zenodo.org/records/17719108',
        'url': 'https://zenodo.org/records/17719108/files/plantseg.zip?download=1',
        'paper': 'https://doi.org/10.1038/s41597-025-06513-4',
        'md5': '9358a66dff88cdd15c4fe009763c40a3',
        'note': 'Optional lesion-only dataset. Not consumed by the three-class severity trainer.',
    },
}


def safe_extract(archive, target):
    target = Path(target).resolve()
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            candidate = (target / item.filename).resolve()
            if not candidate.is_relative_to(target) or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f'Unsafe archive entry: {item.filename}')
        corrupt = z.testzip()
        if corrupt:
            raise ValueError(f'Corrupt archive entry: {corrupt}')
        z.extractall(target)


def download(key, base):
    spec = DATASETS[key]
    base = Path(base); base.mkdir(parents=True, exist_ok=True)
    archive = base / f'{key}.zip'
    destination = base / key
    marker = destination / 'DOWNLOAD.json'
    if marker.exists():
        print(f'{key}: already extracted at {destination}; use a new raw directory for a new version.')
        return
    if destination.exists():
        raise RuntimeError(f'{destination} exists without a completion marker. Inspect it; it will not be overwritten.')
    if not archive.exists():
        partial = archive.with_suffix('.zip.part')
        request = urllib.request.Request(spec['url'], headers={'User-Agent': 'AKSeverity/1.0'})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, open(partial, 'wb') as out:
                total = int(response.headers.get('Content-Length', 0)); received = 0; report = time.monotonic()
                for chunk in iter(lambda: response.read(1024 * 1024), b''):
                    out.write(chunk); received += len(chunk)
                    if time.monotonic() - report > 5:
                        print(f'{key}: {received / 1e6:.1f} MB' + (f' / {total / 1e6:.1f} MB' if total else ''), flush=True)
                        report = time.monotonic()
            if not zipfile.is_zipfile(partial):
                raise RuntimeError(f'Download is not a ZIP. Open {spec["page"]} to check access.')
            partial.replace(archive)
        except Exception:
            print(f'Incomplete download retained at {partial}; rerun restarts it. No credentials are stored.')
            raise
    archive_sha = digest(archive)
    if spec.get('sha256_expected') and archive_sha != spec['sha256_expected']:
        raise RuntimeError('Archive checksum differs from the validated dataset version. Do not silently mix versions.')
    if spec.get('md5'):
        import hashlib
        h = hashlib.md5()
        with archive.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        if h.hexdigest() != spec['md5']:
            raise RuntimeError('PlantSeg archive checksum differs from the pinned Zenodo record.')
    staging = base / f'.{key}.extracting'
    if staging.exists():
        raise RuntimeError(f'Previous extraction staging exists: {staging}. Inspect/remove it before retrying.')
    staging.mkdir()
    safe_extract(archive, staging)
    write_json(staging / 'DOWNLOAD.json', dict(**spec, sha256=archive_sha, bytes=archive.stat().st_size))
    staging.rename(destination)
    print(f'{key}: ready at {destination}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', choices=list(DATASETS), default=['pds', 'rice'])
    p.add_argument('--raw-root', type=Path, default=ROOT / 'data/raw')
    args = p.parse_args()
    for name in args.datasets:
        download(name, args.raw_root)


if __name__ == '__main__':
    main()
