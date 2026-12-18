# BlinkVideoMAE

<p align="center">
  <strong>Temporal Heads for VideoMAE in In-the-Wild Eye Blink Detection: An Empirical Study</strong>
</p>

<p align="center">
  <strong>Abdelhakim Chergui</strong> · <strong>Belkacem Hedadi</strong> · <strong>Salah Eddine Bekhouche</strong> · <strong>Azeddine Benlamoudi</strong>
</p>

<p align="center">
  University Center of Barika, Algeria · University of the Basque Country (UPV/EHU), Spain · Kasdi Merbah University of Ouargla, Algeria
</p>

<p align="center"><em>Manuscript under review.</em></p>

---

This repository is the official PyTorch implementation of the paper. **BlinkVideoMAE** fine-tunes
a Kinetics-pretrained VideoMAE-Base backbone end-to-end and adds a compact
**Temporal Difference Module (TDM)**. TDM projects the residual between adjacent, spatially pooled
768-dimensional temporal tokens and adds it back, giving the network an explicit motion cue for the
open–closed–open trajectory of a blink, without optical flow. The model is evaluated on pre-cropped
32 × 32 eyes from **HUST-LBEW** (in-domain) and, trained only on HUST-LBEW, on **Epan-EyeBlink2**
(cross-dataset, no target labels).

<p align="center">
  <img src="assets/blinkvideomae_architecture.png" alt="BlinkVideoMAE architecture" width="900">
</p>

*A Kinetics-pretrained VideoMAE encodes 16 frames; spatial average pooling yields
eight temporal tokens; TDM residualizes adjacent-token motion; an MLP predicts blink or non-blink,
optionally preceded by a two-layer temporal Transformer. The main model of the paper omits the temporal
Transformer.*

## Main results

In-domain (HUST-LBEW) and cross-dataset (Epan-EyeBlink2) results, mean ± standard deviation over
five seeds (42–46). All models are trained on HUST-LBEW span-13 only, and the checkpoint of each
run is selected on a held-out validation split (Table 4 of the paper). "Coll." is the number of
seeds whose selected checkpoint predicts nearly every HUST-LBEW test clip as a blink (specificity
below 0.10).

| Model | HUST-LBEW F1 | HUST-LBEW AUC | Epan-EyeBlink2 F1 | Epan-EyeBlink2 AUC | Coll. |
|---|---|---|---|---|---|
| VideoMAE | 0.824 ± 0.083 | 0.848 ± 0.132 | 0.442 ± 0.125 | 0.593 ± 0.047 | 0/5 |
| **VideoMAE + MLP** | **0.864 ± 0.020** | **0.909 ± 0.017** | 0.332 ± 0.117 | 0.626 ± 0.110 | 0/5 |
| VideoMAE + TDM | 0.832 ± 0.054 | 0.877 ± 0.068 | 0.311 ± 0.134 | 0.560 ± 0.062 | 0/5 |
| VideoMAE + TDM-NL | 0.797 ± 0.079 | 0.786 ± 0.199 | 0.399 ± 0.112 | 0.594 ± 0.141 | 1/5 |
| VideoMAE + Enc | 0.757 ± 0.102 | 0.658 ± 0.232 | 0.452 ± 0.132 | 0.495 ± 0.215 | 2/5 |
| VideoMAE + TDM + Enc | 0.772 ± 0.076 | 0.686 ± 0.221 | 0.496 ± 0.141 | 0.507 ± 0.161 | 3/5 |
| R3D-18 | 0.771 ± 0.018 | 0.781 ± 0.024 | 0.493 ± 0.086 | 0.496 ± 0.021 | 0/5 |
| *All-blink predictor (reference)* | *0.717* | *0.500* | *0.592* | *0.500* | — |

### Native 10-frame span

HUST-LEBW also distributes a tighter 10-frame span of the same events (five temporal tokens after
tubelet embedding). The span-10 variants in this repository read the 10 frames natively, with a
resized sin-cos position-embedding table (Table 8 of the paper):

| Model | HUST-LBEW F1 | Epan-EyeBlink2 F1 | Epan-EyeBlink2 AUC |
|---|---|---|---|
| VideoMAE + TDM (13 frames) | 0.832 ± 0.054 | 0.311 ± 0.134 | 0.560 ± 0.062 |
| VideoMAE + TDM (10 frames) | 0.816 ± 0.066 | 0.430 ± 0.192 | 0.693 ± 0.091 |
| VideoMAE + TDM + Enc (13 frames) | 0.772 ± 0.076 | 0.496 ± 0.141 | 0.507 ± 0.161 |
| VideoMAE + TDM + Enc (10 frames) | 0.826 ± 0.044 | 0.312 ± 0.091 | 0.748 ± 0.155 |

The two spans use different Epan-EyeBlink2 test sets (N = 138 clips, blink ratio 0.42, at 13
frames; N = 152 clips, blink ratio 0.47, at 10 frames), so their all-blink reference F1 differs:
0.592 versus 0.643.

## Installation

Install PyTorch and torchvision for your platform, then:

```bash
pip install transformers accelerate datasets numpy pandas scikit-learn pillow av opencv-python decord
```

## Data preparation

Both datasets are hosted on the Hugging Face Hub:
[`Bekhouche/HUST-LBEW`](https://huggingface.co/datasets/Bekhouche/HUST-LBEW) (training and
in-domain test crops) and
[`Bekhouche/Epan-EyeBlink2`](https://huggingface.co/datasets/Bekhouche/Epan-EyeBlink2)
(cross-dataset test crops). The scripts read them from local folders, so download them into
`datasets/` from the repository root:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('Bekhouche/HUST-LBEW', repo_type='dataset', local_dir='datasets/HUST-LBEW')"
python -c "from huggingface_hub import snapshot_download as d; d('Bekhouche/Epan-EyeBlink2', repo_type='dataset', local_dir='datasets/Epan-EyeBlink2')"
```

Splits, columns and the expected folder names are described in
[`datasets/README.md`](datasets/README.md).

## Reproducing the experiments

Run from anywhere; each script adds its own folder to `sys.path`:

```bash
python src/run_experiments.py                                            # all seven experiments
python src/run_experiments.py --exp videomae_baseline ablate_temporal    # selected experiments
python src/run_videomae_baseline.py                                      # standalone VideoMAE baseline
python src/run_blinkvideomae_tdm_enc.py                                  # standalone TDM + Transformer model
```

`--exp` accepts any of the seven keys below:

| `--exp` key | Architecture |
|---|---|
| `videomae_baseline` | VideoMAE with a freshly initialized classification head; no TDM, no added temporal Transformer |
| `ablate_temporal` | VideoMAE + TDM; no added temporal Transformer |
| `ablate_tdm` | VideoMAE + two-layer temporal Transformer; no TDM |
| `blinkvideomae` | VideoMAE + TDM + two-layer temporal Transformer |
| `r3d18_baseline` | Kinetics-pretrained 3D ResNet-18 |
| `blinkvideomae_span10_tdm` | VideoMAE + TDM, no added temporal Transformer; native 10-frame clip span |
| `blinkvideomae_span10` | VideoMAE + TDM + two-layer temporal Transformer; native 10-frame clip span |

`run_videomae_baseline.py` and `run_blinkvideomae_tdm_enc.py` are standalone versions of
`videomae_baseline` and `blinkvideomae`.

Every run uses seed 42 (`set_seed(42)` and `TrainingArguments(seed=42)`). The paper reports the
mean and standard deviation over five seeds (42–46), with the checkpoint of each run selected on a
held-out validation split. Output is written under `src/outputs/`:

| Script | Output folder | Files |
|---|---|---|
| `run_experiments.py` | `src/outputs/experiments/<experiment>/` | `metrics.json`, `predictions/<experiment>_HUST.csv`, `predictions/<experiment>_Epan.csv`; plus `src/outputs/experiments/summary.json` |
| `run_videomae_baseline.py` | `src/outputs/model1/` | `predictions/Model1_HUST_Predictions.csv`, `predictions/Model1_Epan_Predictions.csv` |
| `run_blinkvideomae_tdm_enc.py` | `src/outputs/model2/` | `predictions/Model2_HUST_Predictions.csv`, `predictions/Model2_Epan_Predictions.csv` |

Each output folder also holds the Hugging Face Trainer checkpoints.

## Citation

If you find this work or this code useful in your research, please cite our paper:

```bibtex
@article{chergui2026temporal,
  title   = {Temporal Heads for {VideoMAE} in In-the-Wild Eye Blink Detection: An Empirical Study},
  author  = {Chergui, Abdelhakim and Hedadi, Belkacem and Bekhouche, Salah Eddine and Benlamoudi, Azeddine},
  journal = {Manuscript under review},
  year    = {2026}
}
```

If you use the HUST-LBEW or Epan-EyeBlink2 data, please also cite the original HUST-LEBW
release ([project page](https://thorhu.github.io/Eyeblink-in-the-wild/), whose terms apply to HUST-LBEW),
the paper that introduced Epan-EyeBlink2, and the two clip packs used in this study:

```bibtex
@article{hu2020towards,
  title   = {Towards Real-Time Eyeblink Detection in the Wild: Dataset, Theory and Practices},
  author  = {Hu, Guilei and Xiao, Yang and Cao, Zhiguo and Meng, Lubin and Fang, Zhiwen and Zhou, Joey Tianyi and Yuan, Junsong},
  journal = {IEEE Transactions on Information Forensics and Security},
  volume  = {15},
  pages   = {2194--2208},
  year    = {2020}
}
```

```bibtex
@misc{hustlbew2024,
  title        = {{HUST-LBEW}: eye clips derived from the {HUST-LEBW} dataset [dataset]},
  year         = {2024},
  howpublished = {Hugging Face},
  url          = {https://huggingface.co/datasets/Bekhouche/HUST-LBEW}
}
```

```bibtex
@misc{bekhouche2024epaneyeblink2,
  title        = {Epan-EyeBlink2 [dataset]},
  author       = {Bekhouche, Salah Eddine},
  year         = {2024},
  howpublished = {Hugging Face},
  url          = {https://huggingface.co/datasets/Bekhouche/Epan-EyeBlink2}
}
```

```bibtex
@article{bekhouche2022pyramid,
  title   = {Spatiotemporal {CNN} with Pyramid Bottleneck Blocks: Application to Eye Blinking Detection},
  author  = {Bekhouche, Salah Eddine and Kajo, Ibrahim and Ruichek, Yassine and Dornaika, Fadi},
  journal = {Neural Networks},
  volume  = {152},
  pages   = {150--159},
  year    = {2022},
  doi     = {10.1016/j.neunet.2022.04.010}
}
```
