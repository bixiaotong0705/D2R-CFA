"""Archived single-forward OBB center, score and size refinement operators."""

import math

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import batch_probiou

XYWHR = [0, 1, 2, 3, 6]
NATIVE = BaseValidator.__new__(BaseValidator)
NATIVE.iouv = torch.linspace(.50, .95, 10)
MASKS = {"size": (0, 0, 1, 1, 0)}
FEATURES = (
    "score", "x", "y", "log_long", "log_short", "cos_angle", "sin_angle",
    "log_count", "weighted_overlap", "center_spread", "shape_spread", "angle_spread",
    "rival", "weighted_score", "vote_move", "car", "truck", "freight", "bus", "van",
)


def wrap_axis(angle):
    return (angle + np.pi / 2) % np.pi - np.pi / 2


@torch.inference_mode()
def consensus(kept, decoded, iou):
    """Use the existing center vote plus orientation-equivalent side/angle evidence."""
    center = kept.clone()
    shape = kept.clone()
    dense = decoded[0].T
    extras = kept.new_zeros((len(kept), 8))
    for cls in range(5):
        rows = kept[:,5] == cls
        if not rows.any():
            continue
        active = dense[:,4+cls] > .25
        if not active.any():
            continue
        d = dense[active]
        k = kept[rows]
        overlap = iou(torch.cat((k[:,:4],k[:,-1:]),-1),torch.cat((d[:,:4],d[:,-1:]),-1))
        owner = overlap.argmax(dim=0)
        belongs = torch.arange(len(k),device=k.device)[:,None] == owner
        support = belongs & (overlap >= .70)
        weights = overlap * support * d[:,4+cls]
        size = weights.sum(dim=1,keepdim=True)
        norm = size.clamp_min(1e-7)
        ctr = weights @ d[:,:2] / norm
        xy = torch.where(size > 0,.5*(k[:,:2]+ctr),k[:,:2])
        center[rows,:2] = xy
        shape[rows,:2] = xy

        orient = torch.remainder(d[:, -1] - k[:,None,-1] + math.pi/2, math.pi)-math.pi/2
        swap = orient.abs() > math.pi/4
        shift = torch.where(swap,orient-orient.sign()*math.pi/2,orient)
        primary,secondary = d[:,2].clamp_min(1e-6).log(),d[:,3].clamp_min(1e-6).log()
        lw = torch.where(swap,secondary,primary)
        lh = torch.where(swap,primary,secondary)
        means = torch.stack(((weights*lw).sum(1),(weights*lh).sum(1)),dim=1)/norm
        base = k[:,2:4].clamp_min(1e-6).log()
        shape[rows,2:4] = torch.where(size>0, (.5*(base+means)).exp(),k[:,2:4])
        shift_mean = (weights*shift).sum(1)/norm[:,0]
        shape[rows,-1] = torch.where(size[:,0]>0,k[:,-1]+.5*shift_mean,k[:,-1])

        dist=((d[None,:,:2]-ctr[:,None,:])/(k[:,None,2:4].clamp_min(1))).square().sum(-1)
        center_spread = ((weights*dist).sum(1)/norm[:,0]).clamp_min(0).sqrt()
        shape_error=(lw-means[:,0:1]).square()+(lh-means[:,1:2]).square()
        shape_spread=((weights*shape_error).sum(1)/norm[:,0]).clamp_min(0).sqrt()
        angle_spread=((weights*(shift-shift_mean[:,None]).square()).sum(1)/norm[:,0]).clamp_min(0).sqrt()
        others = torch.cat((d[:,4:4+cls], d[:,5+cls:9]), -1).amax(1)
        rival = (support * others).amax(1)
        extras[rows] = torch.stack((support.sum(1).float().log1p(),
                           (weights*overlap).sum(1)/norm[:,0],center_spread,shape_spread,
                           angle_spread,rival,(weights*d[:,4+cls]).sum(1)/norm[:,0],
                           (xy-k[:,:2]).norm(dim=1)/k[:,2:4].amin(1).clamp_min(1)), dim=1)

    angle = torch.where(kept[:,2]>=kept[:,3],kept[:,-1],kept[:,-1]+math.pi/2)
    prior = torch.stack((kept[:,4],kept[:,0]/672,kept[:,1]/544,
                         kept[:,2:4].amax(1).clamp_min(1).log(),
                         kept[:,2:4].amin(1).clamp_min(1).log(),
                         (2*angle).cos(),(2*angle).sin()),dim=1)
    cls = torch.nn.functional.one_hot(kept[:,5].long(),5).float()
    features=torch.cat((prior,extras,cls),dim=1)
    assert features.shape==(len(kept),len(FEATURES)) and torch.isfinite(features).all()
    assert torch.equal(center[:, 4:],kept[:,4:])
    assert torch.equal(shape[:,4:6],kept[:,4:6])
    return center,shape,features


def boxes(rows):
    return torch.from_numpy(np.ascontiguousarray(rows[:, XYWHR]))


def match(view, pred):
    overlap = batch_probiou(torch.from_numpy(view['gt']), boxes(pred))
    tp = NATIVE.match_predictions(torch.from_numpy(pred[:, 5]), torch.from_numpy(view['target']), overlap)
    return tp.numpy(), overlap.numpy()


def paired_at75(view):
    pred = view['pred']
    _, overlay = match(view, pred)
    same = view['target'][:, None] == pred[:, 5]
    pairs = np.argwhere((overlay >= .75) & same)
    if len(pairs) > 1:
        pairs = pairs[overlay[tuple(pairs.T)].argsort()[::-1]]
        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
    return pairs[:, 0], pairs[:, 1]


def residual(base, truth):
    angle = base[:, 4]
    a = np.cos(angle)
    b = np.sin(angle)
    offset = truth[:, :2] - base[:, :2]
    dx = (offset[:, 0] * a + offset[:, 1] * b) / base[:, 2]
    dy = (-offset[:, 0] * b + offset[:, 1] * a) / base[:, 3]
    da = wrap_axis(truth[:, 4] - angle)
    swap = np.abs(da) > np.pi / 4
    sides = truth[:, 2:4].copy()
    sides[swap] = sides[swap, ::-1]
    sides = np.log(sides / base[:, 2:4])
    da = wrap_axis(da + swap * (np.pi / 2))
    return np.column_stack((dx, dy, sides, da))


def design(x, mean, scale):
    return np.column_stack((np.ones(len(x)), np.clip((x - mean) / scale, -4, 4)))


def fit_geometry(views):
    columns, outputs = [], []
    for view in views:
        gt, pred = paired_at75(view)
        columns.append(view['features'][pred])
        outputs.append(residual(view['pred'][pred][:, XYWHR], view['gt'][gt]))
    x = np.concatenate(columns).astype(np.float64)
    y = np.clip(np.concatenate(outputs), -.25, .25).astype(np.float64)
    assert len(x) >= 1000 and np.isfinite(y).all()
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .001)
    x = design(x, mean, scale)
    ridge = np.eye(x.shape[1]) * (.04 * len(x))
    ridge[0, 0] = 0
    initial = np.linalg.solve(x.T @ x + ridge, x.T @ y)
    # Reweight joint outliers once to reduce annotation mismatch in close boxes.
    error = np.linalg.norm(x @ initial - y, axis=1)
    weights = np.minimum(1, .12 / np.maximum(error, 1e-6))
    coef = np.linalg.solve(x.T @ (weights[:, None] * x) + ridge, x.T @ (weights[:, None] * y))
    assert np.isfinite(coef).all()
    return dict(mean=mean, scale=scale, coef=coef, fit_boxes=len(x))


def correct_geometry(view, model):
    corrected = view['pred'].copy()
    x = design(view['features'], model['mean'], model['scale'])
    dx, dy, dw, dh, da = np.clip(x @ model['coef'], -.10, .10).T
    theta = corrected[:, 6]
    cos, sin = np.cos(theta), np.sin(theta)
    moved_x = dx * corrected[:, 2]
    moved_y = dy * corrected[:, 3]
    corrected[:, 0] += cos * moved_x - sin * moved_y
    corrected[:, 1] += sin * moved_x + cos * moved_y
    corrected[:, 2] *= np.exp(dw)
    corrected[:, 3] *= np.exp(dh)
    corrected[:, 6] += da
    return corrected


def make_view(row,mode):
    pred=np.asarray(row['predictions'][mode],dtype=np.float32).reshape(-1,7)
    features=np.asarray(row['features'],dtype=np.float32).reshape(-1,20)
    assert len(pred)==len(features) and len(pred)<=300
    assert (pred[:,4]>.25).all() and np.isfinite(pred).all() and np.isfinite(features).all()
    return dict(image=row['name'],pred=pred,target=np.asarray(row['target'],dtype=np.int64),
                gt=np.asarray(row['gt'],dtype=np.float32).reshape(-1,5),features=features)


def fit_ranker(rows, mode):
    x, y, classes=[],[],[]
    for sample in rows:
        view=make_view(sample,mode)
        pred=view['pred']
        truth,_=match(view,pred)
        assert truth.shape==(len(pred),10)
        y.append(.5*truth[:,0]+.5*truth.mean(axis=1))
        x.append(view['features'])
        classes.append(pred[:,5].astype(int))
    x=np.concatenate(x)
    y=np.concatenate(y)
    c=np.concatenate(classes)
    counts=np.bincount(c,minlength=5)
    assert min(counts)>0
    weights=1/np.sqrt(counts[c])
    model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,
                                       learning_rate=.07,l2_regularization=4,early_stopping=False,random_state=0)
    model.fit(x,y,sample_weight=weights/weights.mean())
    return model,counts.tolist()


def view_for_scoring(row,mode,model,alpha):
    view=make_view(row,mode)
    if alpha and len(view['pred']):
        eps=1e-5
        pred=view['pred']
        u=np.clip((pred[:,4]-.25)/.75,eps,1-eps)
        q=np.clip(model.predict(view['features']),eps,1-eps)
        mix=(1-alpha)*np.log(u/(1-u))+alpha*np.log(q/(1-q))
        view['pred'][:,4]=.25+.75/(1+np.exp(-mix))
        assert (view['pred'][:,4]>.25).all()
    return view


def corrected(views, coeff, mode, strength):
    mask=np.array(MASKS[mode],dtype=np.float64)
    model=dict(coeff,coef=coeff['coef']*mask*strength)
    output=[]
    for view in views:
        prediction=correct_geometry(view,model)
        assert np.array_equal(prediction[:,4:6],view['pred'][:,4:6])
        assert np.isfinite(prediction).all() and (prediction[:,2:4]>0).all()
        output.append(dict(view,pred=prediction))
    return output


def fit_models(views):
    x=np.concatenate([v['features'] for v in views])
    tp=np.concatenate([match(v,v['pred'])[0] for v in views])
    classes=np.concatenate([v['pred'][:,5].astype(int) for v in views])
    counts=np.bincount(classes,minlength=5)
    assert min(counts)>0 and tp.shape==(len(x),10)
    assigned=tp[:,0]
    assert assigned.any() and (~assigned).any()
    weights=1/np.sqrt(counts[classes])
    weights/=weights.mean()
    args=dict(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,learning_rate=.07,
              l2_regularization=4,early_stopping=False,random_state=0)
    hit=HistGradientBoostingClassifier(**args).fit(x,assigned.astype(int),sample_weight=weights)
    quality=HistGradientBoostingRegressor(**args).fit(x[assigned],tp.mean(axis=1)[assigned],
                                                    sample_weight=weights[assigned])
    assert hit.classes_.tolist()==[0,1]
    return dict(hit=hit,quality=quality),dict(boxes=len(x),hits=int(assigned.sum()),counts=counts.tolist())


def logits(p):
    u=np.clip(p,1e-5,1-1e-5)
    return np.log(u/(1-u))


def reorder(views, models, alpha):
    x=np.concatenate([v['features'] for v in views])
    q=models['hit'].predict_proba(x)[:,1]*(.5+.5*np.clip(models['quality'].predict(x),0,1))
    output=[]
    offset=0
    for view in views:
        pred=view['pred'].copy()
        end=offset+len(pred)
        mix=(1-alpha)*logits((pred[:,4]-.25)/.75)+alpha*logits(q[offset:end])
        pred[:,4]=.25+.75/(1+np.exp(-mix))
        assert (pred[:,4]>.25).all() and np.array_equal(pred[:,5],view['pred'][:,5])
        offset=end
        output.append(dict(view,pred=pred))
    assert offset==len(q)
    return output


def feature(view):
    pred = view['pred']
    w, h = pred[:, 2], pred[:, 3]
    return np.column_stack((view['features'], np.log(w), np.log(h), pred[:, 4],
                            np.log(w / h), np.cos(2 * pred[:, 6]),
                            np.sin(2 * pred[:, 6])))


def fit_oriented_geometry(fit):
    xs, ys, cs = [], [], []
    for view in fit:
        gt_ids, pred_ids = paired_at75(view)
        pred = view['pred'][pred_ids]
        raw = residual(pred[:, XYWHR], view['gt'][gt_ids])
        xs.append(feature(view)[pred_ids])
        ys.append(np.clip(raw[:, 2:], -.15, .15))
        cs.append(pred[:, 5].astype(int))
    x, y, c = [np.concatenate(v) for v in (xs, ys, cs)]
    counts = np.bincount(c, minlength=5)
    assert min(counts) >= 100 and np.isfinite(x).all() and np.isfinite(y).all()
    weights = 1 / np.sqrt(counts[c])
    weights /= weights.mean()
    spec = dict(max_iter=120, max_leaf_nodes=15, min_samples_leaf=40, learning_rate=.075,
                l2_regularization=4, max_bins=63, random_state=0, early_stopping=False)
    fitted = [HistGradientBoostingRegressor(**spec).fit(x, y[:, i], sample_weight=weights)
              for i in range(3)]
    return fitted, counts.tolist()


def corrections(views, fitted):
    x = np.concatenate([feature(v) for v in views])
    delta = np.column_stack([m.predict(x) for m in fitted])
    delta = np.clip(delta, [-.09, -.09, -.045], [.09, .09, .045])
    boundaries = np.cumsum([len(v['pred']) for v in views[:-1]])
    return np.split(delta, boundaries)


def apply(views, updates, size, angle):
    output = []
    for view, delta in zip(views, updates, strict=True):
        pred = view['pred'].copy()
        pred[:, 2:4] *= np.exp(size * delta[:, :2])
        pred[:, 6] += angle * delta[:, 2]
        assert np.array_equal(pred[:, 4:6], view['pred'][:, 4:6])
        output.append(dict(view, pred=pred))
    return output
