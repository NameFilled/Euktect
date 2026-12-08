"""HyenaDNA construction utilities. Import only after the applicable gate passes."""
import copy
import importlib.util


def load_backbone(path):
    spec = importlib.util.spec_from_file_location('pinned_hyenadna', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def construct(module, width, d_model=256, n_layer=4, d_inner=1024, dropout=0.0):
    import torch
    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = module.HyenaDNAModel(**copy.deepcopy(dict(
                d_model=d_model, n_layer=n_layer, d_inner=d_inner, vocab_size=12,
                use_head=False, resid_dropout=dropout, embed_dropout=dropout,
                layer=dict(l_max=width, order=2, filter_order=64,dropout=0.0,filter_dropout=0.0))))
            self.head=torch.nn.Linear(d_model,4)

        def forward(self, ids):
            if ids.ndim != 2 or ids.shape[1] != width:
                raise ValueError('actual fragment length mismatch')
            return self.head(self.backbone(ids).float().mean(dim=1))
    return Classifier()


def parameter_groups(model, lr, weight_decay):
    groups={}
    for name,p in model.named_parameters():
        if not p.requires_grad:
            continue
        settings=dict(lr=lr,weight_decay=0.0 if p.ndim<2 or name.endswith('.bias') else weight_decay)
        settings.update(getattr(p,'_optim',{}))
        if set(settings)-{'lr','weight_decay'}:
            raise ValueError('unsupported Hyena optimizer metadata')
        key=tuple(sorted(settings.items()))
        groups.setdefault(key,dict(params=[],**settings))['params'].append(p)
    return list(groups.values())
