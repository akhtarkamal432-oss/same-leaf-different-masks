# Dataset audit: 4 October 2026 (one line corrected 20 November 2026)

The PDS and rice archives were downloaded and all **690 original image–mask pairs**
were decoded during development. These counts are measured, not inferred from a
dataset description. No images or trained weights are bundled in this code package.

| Dataset / disease | Imported | Primary benchmark |
|---|---:|---:|
| PDS: cedar apple rust | 80 | 80 |
| PDS: soybean bacterial blight | 80 | 80 |
| PDS: wheat stripe rust | 80 | 80 |
| Rice: bacterial blight | 150 | 148 |
| Rice: blast | 150 | 108 |
| Rice: brown spot | 150 | 150 |
| **Total** | **690** | **646** |

## Annotation conflicts found in the source data

There are **22 groups of two pixel-identical rice images with different canonical
masks**, covering 44 records. Different encoded JPEG bytes were compared after RGB
decoding, so this is an image-content check. All 22 pairs have conflicting masks;
none is simply a repeated identical image–mask pair.

Across these pairs, the absolute difference in annotated severity ranges from
0.0057 to **13.7631 percentage points** (mean 2.3699; median 1.1707). See the bundled
`audits/rice_annotation_conflicts.csv` for sample IDs and paired severity values.
This audit does not determine which annotation is correct. Some very small ratio
differences can still accompany meaningful spatial annotation differences.

The default importer excludes all 44 records, yielding **240 PDS + 406 rice**.
The original data are never deleted. `source_manifest.csv` retains all 690 records,
and `annotation_conflicts.csv` contains the 44 flagged records. Use
`--conflict-policy group` in a new prepared directory to retain the full cohort as
a separately named sensitivity analysis. Do not silently select one mask from each
contradictory pair or merge primary and sensitivity results.

## Other checks performed

- Every expected image exists, decodes as RGB, and has the same dimensions as its mask.
- PDS pairs are 640 × 640. Rice pairs are either 300 × 300 (the field collection) or
  640 × 640; of the 406 rice records in the primary benchmark, 190 are 300 × 300 and 216 are
  640 × 640. (The 4 October version of this file stated that all rice pairs are 300 × 300.)
- Every original mask has only the expected source class IDs and a nonempty leaf.
- Palette indices are retained for rice PNGs; grayscale conversion is not used.
- Canonical masks use exactly 0=background, 1=healthy, 2=lesion.
- Representative image/mask overlays for all six diseases were visually inspected.
  This checks mapping and alignment, not expert annotation correctness of every pixel.
- The 646-record primary manifest contains 641 heuristic groups: 240 PDS and 401 rice.
- No heuristic group crosses folds. Near-duplicate candidates are written for review;
  hashing cannot establish biological or acquisition-session independence.

With seed 42, five folds and pHash grouping distance ≤8, the measured fold counts are:

| Disease | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| PDS: cedar apple rust | 16 | 15 | 15 | 17 | 17 |
| PDS: soybean bacterial blight | 16 | 16 | 16 | 15 | 17 |
| PDS: wheat stripe rust | 15 | 16 | 17 | 17 | 15 |
| Rice: bacterial blight | 29 | 29 | 29 | 32 | 29 |
| Rice: blast | 23 | 22 | 20 | 21 | 22 |
| Rice: brown spot | 29 | 29 | 33 | 30 | 29 |

Manual source groups, a different split seed, different versions or a different
conflict policy require a new manifest and must be reported as a changed protocol.

## Archive fingerprints

PDS, Kaggle version 7, **847,713,411 bytes**, SHA-256:

```text
1abc89f8c8f47ed3e68dfb4ffa911fb752ecb5433daa340445ea4f01d0a21c9a
```

Rice, Kaggle version 1, **59,008,138 bytes**, SHA-256:

```text
3a4512940e824e676bc2a7db7775ee287a5b08c55675383e3a7c6118ae7a5ddc
```

The downloader pins these versions and rejects changed archive bytes. If a provider
repackages a ZIP, investigate the change before updating its expected hash.

PlantSeg v7 was reviewed through its publication and Zenodo metadata; its full
archive was **not** imported or audited here. Its downloader uses the published MD5
`9358a66dff88cdd15c4fe009763c40a3`. It has lesion labels without annotated leaf
boundaries and is not included in the severity benchmark.
