"""Fusion + XYZ prediction and foreground mIoU under the paper protocol."""

import numpy as np
import torch

from .graph import predict as graph_predict
from .pipeline import encode, load_head, make_encoder, make_fusion
from .protocol import AuthorBlocks, AuthorEpisodeSampler, support_subset, tasks
from .experiment import write_json

SETTINGS = ("1w1s", "1w5s", "2w1s", "2w5s")


@torch.no_grad()
def predict_episode(adapter, model, supports, queries, classes, config):
    """Build fused support prototypes and apply XYZ propagation to query scores."""
    inputs = []
    for support in supports:
        idx = support_subset(support, seed=config["subset_seed"])
        features = encode(adapter, support, config)
        mask = support["semantic"][idx] == support["class_id"]
        inputs.append(
            dict(class_id=support["class_id"],
                 features=features[idx],
                 mask=torch.as_tensor(mask, device=adapter.device),
                 coord=support["coord"][idx]))
    bank = model.prototypes(inputs, classes)
    for query in queries:
        logits = model.logits(encode(adapter, query, config), bank).cpu().numpy()
        yield graph_predict(logits, query["coord"])


def count_query(counts, prediction, semantic, classes):
    for label, cid in enumerate(classes, 1):
        pred, true = prediction == label, semantic == cid
        counts[cid] += (np.count_nonzero(pred & true), np.count_nonzero(pred | true),
                        np.count_nonzero(true))


def summarize(totals):
    by_fold = {}
    data = {}
    for (fold, setting), counts in totals.items():
        rows = {}
        for cid, (intersection, union, gt) in counts.items():
            rows[str(cid)] = {
                "intersection": int(intersection),
                "union": int(union),
                "gt_points": int(gt),
                "iou": float(intersection / (union + 1e-10))
            }
        miou = float(np.mean([r["iou"] for r in rows.values()]))
        by_fold[f"S{fold}/{setting}"] = {"mIoU": miou, "per_class": rows}
        data[fold, setting] = miou
    by_setting = {
        s: float(np.mean([data[fold, s] for fold in (0, 1)]))
        for s in SETTINGS
    }
    return {
        "by_fold": by_fold,
        "by_setting": by_setting,
        "overall": float(np.mean(list(by_setting.values())))
    }


def evaluate(args, config, namespace, run):
    torch.set_num_threads(4)
    blocks = AuthorBlocks(args.manifest, namespace)
    if (blocks.dataset != config["dataset"]
            or len(blocks.blocks) != config["novel_block_count"]
            or blocks.manifest.get("coseg_sha256") != config["coseg_sha256"]):
        raise ValueError(
            "Novel block manifest differs from the requested paper protocol")
    adapter = make_encoder(args.weights, config)
    run.update(encoder_source_sha256=adapter.implementation)
    totals, checkpoints = {}, {}
    fold_current, sampler_key = None, None
    for n, (_, fold, way, shot, classes,
            seed) in enumerate(tasks(config["dataset"], config["eval_seed"]), 1):
        if fold != fold_current:
            heads = {}
            for name in ("global", "local"):
                heads[name], checkpoints[f"S{fold}/{name}"] = load_head(
                    args.head_dir, config, fold, name, adapter.device)
            model = make_fusion(heads["global"], heads["local"])
            fold_current = fold
            run.update(checkpoints=checkpoints)
        if (fold, way, shot) != sampler_key:
            sampler = AuthorEpisodeSampler(blocks, fold, way, shot)
            sampler_key = (fold, way, shot)
        supports, queries, classes = sampler.episode(classes, seed)
        counts = totals.setdefault(
            (fold, f"{way}w{shot}s"),
            {cid: np.zeros(3, dtype=np.int64)
             for cid in config["folds"][fold]})
        for query, prediction in zip(
                queries,
                predict_episode(adapter,
                                model,
                                supports,
                                queries,
                                classes,
                                config)):
            count_query(counts, prediction, query["semantic"], classes)
        if n % 100 == 0:
            print(f"{n} episodes complete", flush=True)
    result = summarize(totals)
    run.update(episodes_completed=n, frozen_encoder=adapter.verify_frozen())
    write_json(run.path / "results.json", result)
    return result
