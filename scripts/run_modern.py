"""Run the locked exploratory extension and save selected test outcomes."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from benchmark.data import DATASETS, load_dataset, low_label_masks, mask_hash
from benchmark.models import metrics, set_seed
from benchmark.modern import construct
from scripts.run_study import CONFIG, SEED, SPLITS, EncodedGraph, adjacency, operators, rewire, sha256, torch_sparse

CLASSICS = ("MLP", "GCN", "GraphSAGE")
MODERN = ("c-IGNN", "GPR-GNN", "SGFormer")
NULLS = ("c-IGNN", "GPR-GNN")
PROFILES = {"fixed": CONFIG.copy(), "alt": CONFIG | {"dropout": .25, "lr": .005}}


def train(name, cfg, x, op, hops, propagated, targets, ids):
    set_seed(SEED)
    cls = int(targets.max().item()) + 1
    classic = name in CLASSICS
    if classic:
        model = EncodedGraph(name, x.shape[1], cls, cfg["hidden"], cfg["dropout"])
        def predict(index):
            return model(x[index]) if name == "MLP" else model(x, propagated, op)[index]
    else:
        model = construct(name, x.shape[1], cls, cfg)
        def predict(index):
            return model(x, op, hops, index)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    tr, va, _ = ids
    best_loss, best_epoch, saved = float("inf"), 0, None
    for epoch in range(1, cfg["max_epochs"]+1):
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(predict(tr), targets[tr])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(F.cross_entropy(predict(va), targets[va]))
        if val_loss < best_loss:
            best_loss, best_epoch, saved = val_loss, epoch, copy.deepcopy(model.state_dict())
        if epoch-best_epoch >= cfg["patience"]:
            break
    if saved is None:
        raise RuntimeError(f"Nonfinite validation loss: {name}")
    model.load_state_dict(saved)
    model.eval()
    return predict, dict(validation_loss=best_loss,best_epoch=best_epoch,epochs_executed=epoch,
                         parameters=sum(p.numel() for p in model.parameters()))


def load_saved(root, dataset, seed, name, profile, masks):
    path = (root/"study"/dataset/f"{seed}_20_{name}.json" if profile=="fixed"
            else root/"neural_robustness"/dataset/f"{seed}_{name}_alt.json")
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    assert row["mask_hash"] == mask_hash(masks)
    with np.load(path.with_suffix(".npz")) as arr:
        for p, m in zip(("train","val","test"),masks):
            assert np.array_equal(arr[p], np.flatnonzero(m))
    return path, {k:row[k] for k in ("validation_loss","best_epoch","epochs_executed")}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--results",type=Path,default=Path("results"))
    ap.add_argument("--splits",type=int,nargs="+",default=SPLITS)
    ap.add_argument("--models",nargs="+",choices=CLASSICS+MODERN,default=CLASSICS+MODERN)
    ap.add_argument("--null",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base=args.results
    dataset=args.dataset
    data=load_dataset(dataset,args.data)
    raw_hashes={p.name:sha256(p) for p in (args.data/dataset).glob("**/raw/*") if p.is_file()}
    metadata=json.loads((base/"study"/dataset/"metadata.json").read_text())
    assert raw_hashes==metadata["raw_sha256"], f"Raw files changed: {dataset}"
    x_np=data.x.numpy().astype(np.float32,copy=False)
    x=torch.from_numpy(x_np); y=data.y.numpy(); targets=torch.as_tensor(y)
    a=adjacency(data.edge_index.numpy(),len(y))
    if args.null:
        a,info=rewire(a)
        assert info==metadata["rewiring"], (info, metadata["rewiring"])
    g,s=operators(a)
    g_op,s_op=torch_sparse(g),torch_sparse(s)
    gx=torch.from_numpy(g@x_np); sx=torch.from_numpy(s@x_np)
    h=[x,gx]
    for _ in range(2): h.append(torch.from_numpy(g@h[-1].numpy()))
    out=base/"modern"/dataset
    out.mkdir(parents=True,exist_ok=True)
    regime="rewired" if args.null else "original"
    models=tuple(name for name in args.models if not args.null or name in NULLS)
    # Finish one architecture before moving to the next. Each model's five masks are paired.
    for name in models:
        for split in args.splits:
            dest=out/f"{split}_{name}_{regime}.json"
            if dest.exists() and dest.with_suffix(".npz").exists():
                continue
            masks=low_label_masks(y,split,20)
            ref=base/"study"/dataset/f"{split}_20_MLP.json"
            assert json.loads(ref.read_text())["mask_hash"]==mask_hash(masks)
            ids=tuple(torch.from_numpy(np.flatnonzero(m)) for m in masks)
            records=[]; predictors=[]; start=time.perf_counter()
            for profile,cfg in PROFILES.items():
                record=None
                if name in CLASSICS and not args.null:
                    record=load_saved(base,dataset,split,name,profile,masks)
                if record is not None:
                    path,meta=record
                    records.append(dict(profile=profile,configuration=cfg,source=str(path.relative_to(base)),**meta))
                    predictors.append(path)
                else:
                    op=s_op if name=="GraphSAGE" else g_op
                    prop=sx if name=="GraphSAGE" else gx
                    t=time.perf_counter()
                    model_predict,meta=train(name,cfg,x,op,h,prop,targets,ids)
                    records.append(dict(profile=profile,configuration=cfg,source="new_fit",
                                        fit_seconds=time.perf_counter()-t,**meta))
                    predictors.append(model_predict)
            win=min(range(len(records)),key=lambda i:records[i]["validation_loss"])
            predictor=predictors[win]
            if isinstance(predictor,Path):
                with np.load(predictor.with_suffix(".npz")) as arr:
                    assert np.array_equal(arr["truth"],y[masks[2]])
                    pred=arr["prediction"].copy()
            else:
                with torch.no_grad(): pred=predictor(ids[2]).argmax(1).numpy()
            row=dict(dataset=dataset,split_seed=split,model=name,regime=regime,model_seed=SEED,
                     labels_per_class=20,mask_hash=mask_hash(masks),selected=records[win]["profile"],
                     candidates=records,**metrics(y[masks[2]],pred,np.unique(y[y>=0])),
                     elapsed_seconds=time.perf_counter()-start)
            np.savez_compressed(dest.with_suffix(".npz"),train=np.flatnonzero(masks[0]),
                val=np.flatnonzero(masks[1]),test=np.flatnonzero(masks[2]),truth=y[masks[2]],prediction=pred)
            dest.write_text(json.dumps(row,indent=2))
            print("DONE",dataset,regime,name,split,row["selected"],round(row["macro_f1"],4),
                  round(row["elapsed_seconds"],2),flush=True)

if __name__=="__main__":
    main()
