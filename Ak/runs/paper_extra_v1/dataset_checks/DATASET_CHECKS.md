# Dataset checks

## Images and severity

| dataset | disease | collection | images | groups | severity mean (min to max), % | widths |
|---|---|---|---|---|---|---|
| ALL | ALL | ALL | 646 | 641 | 17.8 (0.30 to 90.0) | 300,640 |
| pds | ALL | ALL | 240 | 240 | 17.0 (0.50 to 65.8) | 640 |
| rice | ALL | ALL | 406 | 401 | 18.3 (0.30 to 90.0) | 300,640 |
| pds | cedar_apple_rust | ALL | 80 | 80 | 2.0 (0.50 to 5.2) | 640 |
| pds | soybean_bacterial_blight | ALL | 80 | 80 | 26.3 (7.52 to 50.4) | 640 |
| pds | wheat_stripe_rust | ALL | 80 | 80 | 22.9 (2.00 to 65.8) | 640 |
| rice | rice_bacterial_blight | ALL | 148 | 146 | 32.8 (1.03 to 90.0) | 300,640 |
| rice | rice_blast | ALL | 108 | 107 | 18.0 (1.02 to 58.0) | 300,640 |
| rice | rice_brown_spot | ALL | 150 | 148 | 4.1 (0.30 to 37.1) | 300,640 |
| rice | ALL | D1_field_300px | 190 | 190 | 13.2 (0.42 to 85.2) | 300 |
| rice | ALL | D2_whitebg_DSC | 80 | 78 | 10.8 (0.38 to 48.0) | 640 |
| rice | ALL | D3_whitebg_other | 136 | 133 | 29.7 (0.30 to 90.0) | 640 |
| rice | rice_bacterial_blight | D1_field_300px | 46 | 46 | 32.9 (3.49 to 85.2) | 300 |
| rice | rice_bacterial_blight | D2_whitebg_DSC | 40 | 40 | 13.8 (1.03 to 48.0) | 640 |
| rice | rice_bacterial_blight | D3_whitebg_other | 62 | 60 | 45.0 (14.10 to 90.0) | 640 |
| rice | rice_blast | D1_field_300px | 50 | 50 | 14.6 (2.14 to 58.0) | 300 |
| rice | rice_blast | D3_whitebg_other | 58 | 57 | 21.0 (1.02 to 50.1) | 640 |
| rice | rice_brown_spot | D1_field_300px | 94 | 94 | 2.9 (0.42 to 16.2) | 300 |
| rice | rice_brown_spot | D2_whitebg_DSC | 40 | 38 | 7.8 (0.38 to 37.1) | 640 |
| rice | rice_brown_spot | D3_whitebg_other | 16 | 16 | 1.8 (0.30 to 7.6) | 640 |

## Rice grade folders against area grades from the masks

450 images in Severity_* folders (all 450 rice records, including the 44 excluded ones).

**rice_bacterial_blight**: agreement 100.0% (150 images); folder grade higher in 0, lower in 0.

```
area_grade     1   2   3   4   5
folder_grade                    
1             22   0   0   0   0
2              0  36   0   0   0
3              0   0  50   0   0
4              0   0   0  32   0
5              0   0   0   0  10
```

**rice_blast**: agreement 82.0% (150 images); folder grade higher in 27, lower in 0.

```
area_grade     1   2   3  4
folder_grade               
1             28   0   0  0
2              3  51   0  0
3              0  12  39  0
4              0   6   4  5
5              0   2   0  0
```

**rice_brown_spot**: agreement 74.0% (150 images); folder grade higher in 39, lower in 0.

```
area_grade      1  2  3
folder_grade           
1             108  0  0
2              17  3  0
3               3  3  0
4               3  1  1
5               3  7  1
```

## SegmentationClass2

folder  masks  masks_in_segmentationclass2  shared_names  pixel_identical
  b150    150                          150           150              150
 bb150    150                          150           150              150
 bs150    150                          150           150              150

## Transfer reference: constant equal to the source dataset mean severity

source target       collection  constant  images   mae
   pds   rice              ALL     17.04     406 15.02
   pds   rice   D1_field_300px     17.04     190 14.14
   pds   rice   D2_whitebg_DSC     17.04      80 10.14
   pds   rice D3_whitebg_other     17.04     136 19.12
  rice    pds              ALL     18.27     240 13.23

