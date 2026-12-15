# Model weights

## Utonia-Small

Download the encoder checkpoint from the [official Utonia model repository](https://huggingface.co/Pointcept/Utonia/tree/main).

| File | Download |
| --- | --- |
| `utonia_small.pth` | [Hugging Face](https://huggingface.co/Pointcept/Utonia/resolve/main/utonia_small.pth) |

Save the file here, or pass its location with `--weights`. The expected SHA-256 is

```text
3d7afb731771556ebdf20abd1b6a1f022d9b9f105db8446f5eff02037f7fceb9
```

The download provides the frozen encoder. Our Global and Local heads are trained separately. Utonia's pretrained weights retain the license specified in the [official repository](https://github.com/Pointcept/Utonia#license).

## Global and Local heads

Train the heads with `train_heads.py`. Each dataset produces four checkpoints under its run's `heads/` directory.

```text
heads/
├── s3dis_S0_global.pth
├── s3dis_S0_local.pth
├── s3dis_S1_global.pth
└── s3dis_S1_local.pth
```

For ScanNet, the prefix is `scannet`. Set `--head-dir` to this directory when evaluating. Both datasets together produce eight head checkpoints. Head checkpoints are not included in this source package and no public head download has been provided.

Each checkpoint contains the head state dictionary, dataset, fold, feature representation, training seed, epoch, and encoder hash. The loader also accepts the original checkpoint suffixes `semantic_1` for Global and `geometry_8` for Local.
