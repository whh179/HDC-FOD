# HDC-FOD

HDC-FOD detects small foreign object debris in single RGB images under blur, low light, and partial occlusion. The detector adds a stride-4 high-resolution pathway and joint detail and context enhancement to the RetinaNet–BiFormer–CARAFE baseline. A weighted P3 region classifier is used during training.

## Installation

Use Python 3.11. The reported experiments used PyTorch 2.7.1 and torchvision 0.22.1 on CUDA. Install the corresponding PyTorch wheels for your platform first. The commands below use paths relative to the repository root.

~~~bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python hdc_fod.py --help
~~~

## Datasets

Download the 300×300 Pascal VOC v2.1 archive from the [FOD-A authors' repository](https://github.com/FOD-UNOmaha/FOD-data) and prepare the fixed split. This yields 3,020 training images and 619 development images. The official test split is not used for the reported development scores. Image IDs and file names for the study splits are recorded in `splits/`.

~~~bash
python prepare_foda_full31.py --archive FOD-A.zip --output data/foda_full31
python hdc_fod.py views --annotations data/foda_full31/annotations/instances_pilot_val.json --images data/foda_full31/images/trainval --output data/source_views
~~~

The external evaluation uses 142 test images and 141 boxes from the [Roboflow FOD-detect project](https://universe.roboflow.com/fod-nmr7o/fod-detect), specifically the v1 Pascal VOC export identified in the local archive metadata. The public project page currently lists other versions. To reproduce this evaluation, use a copy of the exact v1 export and convert it with `python prepare_external.py --archive <v1-voc-archive.zip> --output data/fod_detect_v1`. The external test list is in `splits/fod_detect_v1_test.csv`. Generate its degraded views with the same `views` command using its annotation file and original images.

## Train and evaluate

The reported final model was trained from a shared FOD-A parent checkpoint. Supply that checkpoint to repeat the final 800-step stage. Select `M0`, `M1`, `M2`, or `M3` for the baseline, region classifier, addition of the P2 pathway and C2 fine-tuning, or full model, respectively. The experiment wrapper can also start from the official torchvision COCO RetinaNet weights when `--parent` is omitted. The COCO-start run differs from the paper's staged recipe.

~~~bash
python hdc_fod.py train --configuration M3 --parent checkpoints/parent.pth --annotations data/foda_full31/annotations/instances_pilot_train.json --images data/foda_full31/images/trainval --output runs/hdc_fod_m3
python hdc_fod.py fold --checkpoint runs/hdc_fod_m3/last.pth --output runs/hdc_fod_m3/deployment.pth
python hdc_fod.py evaluate --checkpoint runs/hdc_fod_m3/deployment.pth --annotations data/foda_full31/annotations/instances_pilot_val.json --images data/foda_full31/images/trainval --views data/source_views --output outputs/foda
~~~

Evaluation writes COCO predictions and scores. The default uses explicit 480×480 antialiased input resizing for the main comparison. Use `--native-resize` to match the historical ablation evaluation. With `--single-class` and the external COCO annotations, source classes are mapped to one FOD class and class-agnostic NMS is applied. Metrics in the JSON output are fractions.

The repository contains the method, training and evaluation tools, and split lists. Dataset images, model checkpoints, and comparator training runs are separate resources. Exact reproduction of saved results requires access to the corresponding checkpoints and dataset exports.

## Attribution

See [third-party notices](THIRD_PARTY.md) for the components and their license files.
