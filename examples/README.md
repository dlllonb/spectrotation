# 12-10 example

The 12-10 dataset (photos not in the repo). The targets are stand-ins (the 12-10 photos have no FARO targets): two
points 4.05 m apart on the screen, along the string-end chord of each photo.

```
P=/path/to/upenn12-10          # the 12-10 photos (not in the repo)
spectrotation calibrate $P/IMG_7581.JPG $P/IMG_7582.JPG $P/IMG_7588.JPG $P/IMG_7589.JPG \
    --reference $P/IMG_7586.JPG --f-px 8800 --screen-offset-mm 60 -o calibration_1210.json
spectrotation measure calibration_1210.json $P/IMG_75{81..90}.JPG $P/IMG_759{2,3,4}.JPG \
    --targets examples/targets_1210.json --settings examples/settings_1210.csv \
    --encoder examples/encoder_1210.csv -o out_1210
spectrotation measure calibration_1210.json $P/IMG_7588.JPG --targets examples/targets_1210.json -o out_7588
```
