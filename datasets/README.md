# datasets/

A local copy of the two datasets can be kept in this folder (it is ignored by git):

```
datasets/
├── HUST-LBEW/          # training and in-domain test clips
└── Epan-EyeBlink2/     # cross-dataset test clips
```

Both datasets are on the Hugging Face Hub
([`Bekhouche/HUST-LBEW`](https://huggingface.co/datasets/Bekhouche/HUST-LBEW),
[`Bekhouche/Epan-EyeBlink2`](https://huggingface.co/datasets/Bekhouche/Epan-EyeBlink2)).
HUST-LBEW is gated: request access on its page (you accept the terms of the original dataset),
then log in with `hf auth login`. From the repository root:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('Bekhouche/HUST-LBEW', repo_type='dataset', local_dir='datasets/HUST-LBEW')"
python -c "from huggingface_hub import snapshot_download as d; d('Bekhouche/Epan-EyeBlink2', repo_type='dataset', local_dir='datasets/Epan-EyeBlink2')"
```

HUST-LBEW is derived from the HUST-LEBW dataset of Hu *et al.*; the terms of the
[original release](https://thorhu.github.io/Eyeblink-in-the-wild/) apply to it: research only, no
redistribution without the authors' permission. Epan-EyeBlink2 was introduced by Bekhouche *et al.*
(Neural Networks, 2022) and is released under CC BY-NC 4.0.

## Splits

| Dataset | Split | Clips | Span |
|---|---|---|---|
| HUST-LBEW | `train` | 861 | 13 frames |
| HUST-LBEW | `test` | 444 | 13 frames |
| HUST-LBEW | `train_10` | 857\* | 10 frames |
| HUST-LBEW | `test_10` | 443 | 10 frames |
| Epan-EyeBlink2 | `test` | 138 | 13 frames |
| Epan-EyeBlink2 | `test_10` | 152 | 10 frames |

\* One row has an invalid `eye` code; without it, 856 training clips remain.

## Columns

- `video`: the clip, decoded with PyAV (not torchcodec)
- `label`: 0 = `non_blink`, 1 = `blink`
- `eye`: `zuo` = left, `you` = right; the splits of the paper leave out rows with any other value
- `path`: clip identifier (e.g. `training/blink/114/10/you`)
