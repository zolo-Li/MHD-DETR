# MHD-DETR

**Weak-echo small-target fish detection in imaging sonar**

A research implementation of a modified Real-Time Detection Transformer (RT-DETR) for fish detection in sonar imagery. The full configuration integrates a Manhattan-decay attention backbone derived from RMT, a HiLo-based intra-scale feature interaction encoder, and deep robust feature downsampling in cross-scale feature fusion.

## Architecture

```mermaid
flowchart LR
    A[Sonar image] --> B[MDANet / RMT backbone]
    B --> C[Three feature scales]
    C --> D[HiLo-AIFI + cross-scale fusion]
    D --> E[DRFD-based bottom-up fusion]
    E --> F[RT-DETR transformer decoder]
    F --> G[Bounding boxes and confidence scores]
```


## Repository layout

```text
MHD-DETR/
├── mhd_detr/
│   ├── nn/
│   │   ├── mdanet.py              # RMT / MaSA backbone
│   │   ├── hilo_aifi.py           # HiLo and encoder layer
│   │   └── drfd.py                # Cut, convolution and pooling branches
│   ├── preprocessing/
│   │   └── taf_mog2.py            # Temporal averaging + improved MOG2
│   ├── model.py                   # Research-facing MHDDETR API
│   ├── cli.py                     # Train, evaluate, predict and track
│   └── checkpoint.py              # Static checkpoint inspection
├── configs/
│   ├── models/
│   │   ├── MHD-DETR.yaml          # Full graph, original alpha default
│   │   ├── MHD-DETR-alpha09.yaml  # Explicit alternate alpha=0.9
│   │   └── ablation/              # Relevant RT-DETR comparisons
│   ├── datasets/sonar.yaml        # Dataset configuration template
│   └── training/                  # Original backend defaults for review
├── weights/                       
├── demo/                          # Supplied sonar video
├── tools/                         # Benchmark and additional utilities
├── tests/                         # Static checks and optional runtime smoke test
├── third_party/                   # Adapted Ultralytics RT-DETR runtime
├── train.py
├── evaluate.py
├── predict.py
├── track.py
└── preprocess.py
```

## Installation


```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m mhd_detr --help
python tests/test_static.py
```




## Sonar video preprocessing

```bash
python preprocess.py --input demo/sonar.MP4 --output runs/preprocessed/sonar.mp4 --window 5 --mode 4
```


## Training

```bash
python train.py --model configs/models/MHD-DETR.yaml --data configs/datasets/sonar.yaml --imgsz 640 --epochs 200 --batch 4 --device 0
```

The full graph uses RMT-T, 256-channel fusion features, HiLo-AIFI, two DRFD blocks and a 300-query, three-layer RT-DETR decoder. The original supplied HiLo implementation allocates low-frequency heads with `int(num_heads * alpha)`, defaulting to `alpha=0.5`. If the original paper experiment used `alpha=0.9`, use the explicit alternate configuration:

```bash
python train.py --model configs/models/MHD-DETR-alpha09.yaml --data configs/datasets/sonar.yaml --device 0
```

With eight heads, this sets seven low-frequency and one high-frequency head. This configuration is a candidate for the manuscript-specified setting, not a trained or verified checkpoint.

The training wrapper starts from the original backend settings (AdamW, 200 epochs, batch 4, image size 640, learning rate 0.0001, seed 0). 

## Inference and tracking


```bash
python predict.py --weights weights/MDANet-ablation-original.pt --source demo/sonar.MP4 --device 0
python track.py --weights weights/MDANet-ablation-original.pt --source demo/sonar.MP4 --device 0 --tracker botsort.yaml
```




