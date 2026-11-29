"""Small causal grasp-pose regressor. Outputs mm and degrees, not actions."""
from pathlib import Path
import numpy as np
import torch
from torch import nn

INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM = 84, 64, 6


def family_weights(case_ids):
    cases = sorted(set(case_ids))
    if not cases or not case_ids:
        raise ValueError('Expected nonempty training families')
    counts = {case:case_ids.count(case) for case in cases}
    return np.asarray([1./(len(cases)*counts[case]) for case in case_ids], dtype=np.float64)


def fit_statistics(x, y, case_ids):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.shape != (len(case_ids), INPUT_DIM) or y.shape != (len(case_ids), OUTPUT_DIM):
        raise ValueError('Expected training-only Nx84 inputs and Nx6 targets')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite training data')
    weights = family_weights(case_ids)
    def moments(values):
        mean = (values*weights[:,None]).sum(axis=0)
        scale = np.maximum(np.sqrt(((values-mean)**2*weights[:,None]).sum(axis=0)), 1e-3)
        return mean.astype(np.float32), scale.astype(np.float32)
    xm, xs = moments(x); ym, ys = moments(y)
    return dict(input_mean=xm, input_scale=xs, output_mean=ym, output_scale=ys,
                active_features=np.ptp(x, axis=0)>1e-8)


class GraspPoseMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('input_mean', torch.zeros(INPUT_DIM))
        self.register_buffer('input_scale', torch.ones(INPUT_DIM))
        self.register_buffer('active_features', torch.ones(INPUT_DIM, dtype=torch.bool))
        self.register_buffer('output_mean', torch.zeros(OUTPUT_DIM))
        self.register_buffer('output_scale', torch.ones(OUTPUT_DIM))
        self.network = nn.Sequential(nn.Linear(INPUT_DIM,HIDDEN_DIM), nn.Tanh(),
            nn.Linear(HIDDEN_DIM,HIDDEN_DIM), nn.Tanh(), nn.Linear(HIDDEN_DIM,OUTPUT_DIM))
        nn.init.zeros_(self.network[-1].weight); nn.init.zeros_(self.network[-1].bias)

    def set_statistics(self, statistics):
        with torch.no_grad():
            for name, value in statistics.items():
                getattr(self,name).copy_(torch.as_tensor(value, dtype=getattr(self,name).dtype))

    def standardized_output(self, x):
        if x.ndim != 2 or x.shape[1] != INPUT_DIM or not bool(torch.isfinite(x).all()):
            raise ValueError('Expected finite Nx84 runtime features')
        normalized = (x-self.input_mean)/self.input_scale
        normalized = torch.where(self.active_features, normalized, torch.zeros_like(normalized))
        return self.network(normalized)

    def forward(self, x):
        return self.standardized_output(x)*self.output_scale+self.output_mean


def fit(train, validation, *, max_epochs=1500, patience=1501, progress=None, epoch_callback=None):
    """Fit only training rows; teacher validation selects epoch, never gradients."""
    torch.manual_seed(0); torch.set_num_threads(1)
    model = GraspPoseMLP().cpu()
    model.set_statistics(fit_statistics(train['X'],train['target6'],train['case_ids']))
    initial = {name:p.detach().clone() for name,p in model.named_parameters()}
    fixed = {name:b.detach().clone() for name,b in model.named_buffers()}
    x = torch.as_tensor(train['X'], dtype=torch.float32)
    y = (torch.as_tensor(train['target6'], dtype=torch.float32)-model.output_mean)/model.output_scale
    vx = torch.as_tensor(validation['X'], dtype=torch.float32)
    vy = (torch.as_tensor(validation['target6'], dtype=torch.float32)-model.output_mean)/model.output_scale
    weights = torch.as_tensor(family_weights(train['case_ids']), dtype=torch.float32)
    vw = torch.as_tensor(family_weights(validation['case_ids']), dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_epoch, best_state, history = float('inf'),0,None,[]
    for epoch in range(1,max_epochs+1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss = (((model.standardized_output(x)-y)**2).mean(dim=1)*weights).sum()
        if not bool(torch.isfinite(loss)): raise ValueError('Nonfinite pose-training objective')
        loss.backward(); optimizer.step(); model.eval()
        with torch.inference_mode():
            val = float((((model.standardized_output(vx)-vy)**2).mean(dim=1)*vw).sum())
        if not np.isfinite(val): raise ValueError('Nonfinite validation objective')
        if val < best:
            best, best_epoch = val,epoch
            best_state = {name:value.detach().clone() for name,value in model.state_dict().items()}
        row = dict(epoch=epoch,train_standardized_mse=float(loss.detach()),validation_standardized_mse=val,
                   selected_epoch_so_far=best_epoch)
        history.append(row)
        if progress and (epoch==1 or epoch%100==0): progress(row)
        if epoch_callback and (epoch==1 or epoch%100==0 or epoch==max_epochs):
            epoch_callback(epoch, model)
        if epoch-best_epoch >= patience: break
    if best_state is None: raise ValueError('No finite trained model selected')
    model.load_state_dict(best_state); model.eval()
    for name,buffer in model.named_buffers():
        if not torch.equal(buffer,fixed[name]): raise ValueError('Training normalization changed')
    changed = any(not torch.equal(p,initial[name]) for name,p in model.named_parameters())
    head_changed = any(not torch.equal(p,initial[name]) for name,p in model.named_parameters() if name.startswith('network.4.'))
    if not changed or not head_changed: raise ValueError('Selected pose model contains no learned correction')
    return model, dict(selected_epoch=best_epoch,epochs_run=len(history),selected_validation_standardized_mse=best,
        selected_parameters_changed=changed,selected_output_head_changed=head_changed,
        normalization_fit_split='all_eight_training_families_only',normalization_buffers_unchanged=True,
        validation_used_for_optimizer_updates=False,v2_diagnostics_used_for_selection=False,
        optimizer_updates=len(history),training_history=history,
        max_epochs_configured=int(max_epochs),early_stopping_patience=int(patience))


def predict(model, x):
    with torch.inference_mode():
        return model(torch.as_tensor(x,dtype=torch.float32)).cpu().numpy().copy()


def load_model(path):
    payload = torch.load(Path(path),map_location='cpu',weights_only=True)
    if payload.get('kind')!='runtime_grasp_pose_mlp' or payload.get('schema_version')!=1:
        raise ValueError('Wrong runtime grasp checkpoint')
    if payload.get('input_dimension')!=INPUT_DIM or payload.get('output_dimension')!=OUTPUT_DIM:
        raise ValueError('Grasp checkpoint dimension differs')
    model = GraspPoseMLP().cpu(); model.load_state_dict(payload['model_state_dict'],strict=True); model.eval()
    if not all(bool(torch.isfinite(v).all()) for v in model.state_dict().values() if v.is_floating_point()):
        raise ValueError('Nonfinite grasp checkpoint')
    if not bool((model.input_scale>=1e-3).all() and (model.output_scale>=1e-3).all()):
        raise ValueError('Invalid grasp normalization scales')
    for parameter in model.parameters(): parameter.requires_grad_(False)
    return model,payload
