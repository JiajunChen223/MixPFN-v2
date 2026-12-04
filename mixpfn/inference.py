"""Native eight-member TabPFNv2 inference with the frozen MixPFN-v2 adapter."""
import hashlib
import os
import random

import numpy as np
import torch

from .adapter import MixPFNAdapter, attach
from .packets import load_episode, load_packets, with_raw
from .interventions import make_e01_views, original_predictions
from .support import gates, spsa


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def available_support(ref, mean, scale):
    full = spsa(ref,mean,scale)
    n = len(ref['X'])
    mix = (ref['raw'].astype('float64')+full['raw'][n:])*.5
    half = with_raw(dict(full,X=np.concatenate((ref['X'],((mix-mean)/scale).astype('float32')))),mean,scale)
    return {0.:ref,.5:half,1.:full}


def mask_rows(q,mask):
    return {k:v if k=='target_names' else v[mask] for k,v in q.items()}


def predict_block(model, ref, query, mean, scale, backbone, seed, device):
    import tabpfn
    if tabpfn.__version__!='2.0.9':
        raise RuntimeError('The final checkpoint requires native TabPFN 2.0.9')
    set_seed(seed)
    tx,tr = (torch.from_numpy(ref[k]).to(device) for k in ('X','raw'))
    side={'support_labels':torch.from_numpy(ref['Y']).to(device),
          'support_groups':torch.from_numpy(np.unique(ref['groups'],return_inverse=True)[1]).to(device),
          'support_row_ids':ref['row_ids'].tolist(),'label_mode':'current'}
    columns=[]
    for k,target in enumerate(ref['Y'].astype('float64').T):
        if np.std(target)<=1e-12:
            columns.append(np.full(len(query['X']),target.mean(),dtype='float64'))
            continue
        parent=tabpfn.TabPFNRegressor(n_estimators=8,model_path=backbone,device=device,
                                     ignore_pretraining_limits=True,inference_precision=torch.float32,
                                     fit_mode='fit_preprocessors',random_state=seed,n_jobs=2)
        parent.fit(ref['X'],target)
        if len(parent.executor_.ensemble_configs)!=8 or any(x.subsample_ix is not None for x in parent.executor_.ensemble_configs):
            raise RuntimeError('Native regression is outside the frozen eight-member protocol')
        side.update(target_index=k,a_calls=0,b_calls=0)
        values=[]
        with attach(parent.model_,model,side):
            for start in range(0,len(query['X']),16):
                x,r=(torch.from_numpy(query[key][start:start+16]).to(device) for key in ('X','raw'))
                with torch.no_grad():
                    expanded,view=make_e01_views(model.b,tx,x,tr,r,stage_mean=mean,stage_scale=scale)
                side.update(view)
                p=np.asarray(parent.predict(expanded.cpu().numpy()),dtype='float64').reshape(-1)
                values.append(original_predictions(p,len(x)))
        if side['a_calls']!=8*len(values) or side['b_calls']!=8*len(values):
            raise RuntimeError('Final model hooks were not reached in every original ensemble member')
        columns.append(np.concatenate(values))
        del parent
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
    output=np.column_stack(columns)
    if output.shape!=(len(query['X']),ref['Y'].shape[1]) or not np.isfinite(output).all():
        raise ValueError('Invalid native output')
    return output


def predict(support_path, query_path, scaler_path, adapter_path, backbone_path, seed, device, limit=None, episode=None):
    """Return raw fractional predictions and SPSA routes for a held-out packet."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with backbone_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736":
        raise ValueError("Expected the exact TabPFNv2 regression backbone; see docs/inference.md")
    if episode is None:
        ref, query, mean, scale, wavelengths = load_packets(support_path, query_path, scaler_path)
    else:
        ref, query, mean, scale, wavelengths = load_episode(episode)
    if limit is not None:
        if limit < 1:
            raise ValueError("At least one query is needed")
        query = mask_rows(query, slice(0, limit))
    model = MixPFNAdapter.load(adapter_path, ref["Y"].shape[1], device)
    if len(model._wavelength_nm) != scale.size:
        raise ValueError("Checkpoint and input feature widths differ")
    if wavelengths is not None and not np.array_equal(wavelengths, model._wavelength_nm.cpu().numpy()):
        raise ValueError("Input wavelength grid differs from the adapter checkpoint")
    routes = gates(ref["raw"], ref["groups"])(query["raw"])["three_levels"]
    support = available_support(ref, mean, scale) if np.any(routes > 0) else {0.: ref}
    pred = np.empty((len(routes), ref["Y"].shape[1]), dtype="float64")
    for strength in np.unique(routes):
        keep = routes == strength
        pred[keep] = predict_block(
            model, support[float(strength)], mask_rows(query, keep),
            mean, scale, backbone_path, seed, device,
        )
    return dict(raw_fraction=pred, routes=routes, **{
        key: query[key] for key in ("row_ids", "groups", "target_names")
    })
