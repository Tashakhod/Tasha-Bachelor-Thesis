## Cluster launch

Extract into any directory and run from that code directory, adjusting the
scheduler options for your cluster:

```bash
sbatch --partition=your_gpu_partition --gres=gpu:1 run_final_freqfusion.sh \
    --data-root /path/to/Output --manuscript Latin2 --seed 123 --stage all
```

When submitting from elsewhere, pass `--code-dir /path/to/extracted/code`.
The launcher also accepts `--output-root`, `--prediction-root`,
`--pretrained-path`, `--container` and optional `--module` paths/settings.
See all options with:

```bash
bash run_final_freqfusion.sh --help
```

Use `--stage train`, `--stage test` or `--stage all`. Code/data/container relative
paths use the submission directory; output/prediction/weights relative paths
use the code directory. No private cluster directory, module or proxy is forced.
The launchers require Bash, SLURM and Apptainer. Users select partition, GPU type,
account and other resources through ordinary `sbatch` options.

The default container is PyTorch 2.5.1 with CUDA 12.4. The launcher installs
`requirements.txt` unless `--skip-install` is given. Missing pretrained encoder
weights are downloaded before training. Offline runs need an existing local
container and weights file, with `--skip-install`.

The launcher uses pretrained initialization. The Python trainer also supports
`--init scratch`. Low-pass, high-pass and offset resampling remain enabled at
all three fusion stages; fusion activation checkpointing is used in training.

Default checkpoint root: `runs`. Default prediction root: `predictions`.
The default encoder path is `weights/R50+ViT-B_16.npz`. These are relative,
overrideable defaults. All roots and the encoder path can be supplied explicitly.

## Dataset layout

Under `--data-root`, each manuscript directory contains:

| Relative folder | Input |
| --- | --- |
| `train_path/target_images` | Training RGB patches |
| `train_path/target_masks` | Training patch masks |
| `validation_path/target_images` | Validation RGB patches |
| `validation_path/target_masks` | Validation patch masks |
| `validation_path/ms_center_crop` | Validation page ground truth |
| `test_path/target_images` | Test RGB patches |
| `test_path/ms_center_crop` | Test page ground truth |

Patches must already exist at 224×224. Page reconstruction uses 448px windows,
224px stride, a central 224px target and a discarded 1px prediction border.
Dataset files, trained checkpoints and pretrained weights are separate inputs.

## Direct Python use

Use a compatible Python environment and PyTorch 2.5.1 build for your hardware,
then install the requirements:

```bash
python -m pip install -r requirements.txt
python model_freqfusion.py --download --output /path/to/weights/R50+ViT-B_16.npz
python train_freqfusion.py \
    --data-root /path/to/Output --manuscript Latin2 \
    --init pretrained --pretrained-path /path/to/weights/R50+ViT-B_16.npz \
    --output-root /path/to/checkpoints --seed 123
```

The download is needed only for a missing pretrained encoder. Python's default
seed remains 0; the launchers explicitly use 123.

`networks/vit_seg_configs.py` contains the architecture configuration.
`UPSTREAM.json` is required by training. 

## External DIADS evaluation

The custom final DIADS scorer is not included. `--stage all` runs training and
test prediction; `--stage test` runs test prediction from an existing checkpoint.
The launcher writes RGB page predictions and does not invoke an external scorer
or produce a final `diads_metrics.json` report automatically.

Use the original Silvia Zottin SAM/ICDAR 2024 evaluator, linked by the organizers:

- Official Data & Tools page: https://sites.google.com/view/avml-lab-sam-icdar2024/data-tools?authuser=0

Obtain the original evaluator from the official source or the copy distributed
with the dataset. Its directory settings must be adapted to the locations of
your test predictions and ground truth.
