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

This repository accompanies the paper. The paper is an empirical study of temporal heads on a
fine-tuned, Kinetics-pretrained VideoMAE-Base for classifying 32 × 32 eye clips as blink or
non-blink. Six heads, including a linear and a nonlinear **Temporal Difference Module (TDM)** and a
two-layer temporal Transformer, are compared with a 3D ResNet-18. The models are trained on
**HUST-LBEW** with five seeds and a held-out validation split, and **Epan-EyeBlink2** is an unseen
test set (cross-dataset).

<p align="center">
  <img src="assets/blinkvideomae_architecture.png" alt="BlinkVideoMAE architecture" width="900">
</p>

*A Kinetics-pretrained VideoMAE encodes 16 frames; spatial average pooling yields eight temporal
tokens; TDM adds the differences of adjacent tokens; an MLP predicts blink or non-blink, optionally
preceded by a two-layer temporal Transformer.*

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

## Code

The models and the training of the paper are part of the open-source
[TysirAI](https://github.com/tysirai/tysirai) framework (blink pack, from v0.1.2), which replaces
the first-version scripts of this repository. Each model of the paper is a graph of the pack
(`src/tysirai/packs/blink/graphs/` in TysirAI):

| Model in the paper | TysirAI graph |
|---|---|
| VideoMAE | `videomae-baseline` |
| VideoMAE + MLP | `videomae-mlp` |
| VideoMAE + TDM | `blinkvideomae-tdm` |
| VideoMAE + TDM-NL | `blinkvideomae-tdm2` |
| VideoMAE + Enc | `blinkvideomae-enc` |
| VideoMAE + TDM + Enc | `blinkvideomae-tdm-enc` |
| R3D-18 | `r3d18` |
| VideoMAE + TDM (10 frames) | `blinkvideomae-tdm-10` |
| VideoMAE + TDM + Enc (10 frames) | `blinkvideomae-tdm-enc-10` |

```bash
pip install "tysirai[train,video,vision]"
```

The validation split of the paper is in [`splits/`](splits/): one clip `path` per line, for the
13-frame (`13/`) and the 10-frame (`10/`) training sets of HUST-LBEW:

| File | Clips (blink / non-blink) |
|---|---|
| `13/train-sub.txt` | 733 (418 / 315) |
| `13/val.txt` | 128 (73 / 55) |
| `10/train-sub.txt` | 728 (413 / 315) |
| `10/val.txt` | 128 (73 / 55) |

The validation clips come from 67 shots, and both eyes of a shot, in both spans, are on the same
side. The training recipes and the evaluation protocols of the paper are being added to TysirAI
([tysirai/tysirai#373](https://github.com/tysirai/tysirai/issues/373)); the commands to rerun the
experiments will be given here once they are released.

## Data

Both datasets are on the Hugging Face Hub:
[`Bekhouche/HUST-LBEW`](https://huggingface.co/datasets/Bekhouche/HUST-LBEW) (training and
in-domain test clips) and
[`Bekhouche/Epan-EyeBlink2`](https://huggingface.co/datasets/Bekhouche/Epan-EyeBlink2)
(cross-dataset test clips). Splits and columns are described in
[`datasets/README.md`](datasets/README.md).

| Dataset | Access | License |
|---|---|---|
| HUST-LBEW | gated: request access on its page and accept the terms | the terms of the [original HUST-LEBW release](https://thorhu.github.io/Eyeblink-in-the-wild/) (Hu *et al.*): research only, no redistribution without the authors' permission |
| Epan-EyeBlink2 | open | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

## License

The content of this repository (the README, the split files of `splits/` and the figure) is
released under the [Creative Commons Attribution 4.0 International license](LICENSE) (CC BY 4.0).
Third-party content keeps its own license: the two datasets have the licenses given in the
[Data](#data) section, and TysirAI is released under Apache-2.0.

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
