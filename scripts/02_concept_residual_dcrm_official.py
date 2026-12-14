"""Frozen-embedding adapter for the original DCRM implementation (Figure 2)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

# Import the original DCRM model and CLUB training classes.
def ensure_authors_repository(repo):
    """Import official classes by path; NEVER reimplement their losses."""
    repo = Path(repo).expanduser().resolve()
    required = ('models/base.py', 'models/mutual_info.py', 'lib/club.py', 'nn_extensions.py')
    absent = [str(repo / x) for x in required if not (repo / x).is_file()]
    if absent:
        raise FileNotFoundError('Official D-CRM repository is missing files:\n' + '\n'.join(absent)
                                + '\nClone https://github.com/renos/concept-residual-models')
    # Avoid accidentally importing user's local models/ package or other repository.
    sys.path.insert(0, str(repo))
    try:
        from models.base import ConceptModel
        from models.mutual_info import MutualInfoConceptLightningModel
        from nn_extensions import Apply
    except Exception as exc:
        raise RuntimeError(
            f'Could not import ORIGINAL D-CRM classes from {repo}.\n'
            'Install the dependencies listed in its requirements.txt and any imports '
            'required by the checked-out revision (e.g., timm, torch_explain).\n'
            f'Original exception: {exc!r}') from exc
    mod = sys.modules['models.base']
    if Path(mod.__file__).resolve().parent != repo / 'models':
        raise RuntimeError(f'Wrong D-CRM module imported: {mod.__file__}')
    return ConceptModel, MutualInfoConceptLightningModel, Apply, repo


# Train the original DCRM model and restore its best validation checkpoint.
def fit_model(h, c, y, masks, args, official):
    """Official ConceptModel + official Lightning trainer, CLUB and gradients."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader, TensorDataset
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

    ConceptModel, MutualInfoConceptLightningModel, Apply, repo = official
    pl.seed_everything(args.seed, workers=True)
    torch.set_num_threads(args.torch_threads)
    d, k, r = h.shape[1], c.shape[1], args.residual_dim

    # Corresponds to the authors' concept/residual split in experiments/cifar.py,
    # with the frozen pretrained image encoder REPLACED by identity on source U.
    # The learned projection is the trainable final layer after the frozen encoder.
    base = nn.Linear(d, k + r)
    model = ConceptModel(
        base_network=base,
        concept_network=Apply(lambda z: z[..., :k]),
        residual_network=Apply(lambda z: z[..., k:]),
        target_network=nn.Linear(k + r, 2),
        bottleneck_layer=nn.Identity(),
        concept_type='binary',
        training_mode='sequential',
        intervention_aware=False,
        residual_dim=r,
        additive_residual=False,
    )
    # Uses original MutualInformationLoss + CLUB + one estimator step per batch
    # and original supervised concept + target losses (no custom loss code).
    lightning = MutualInfoConceptLightningModel(
        model,
        concept_dim=k,
        residual_dim=r,
        mi_estimator_hidden_dim=args.mi_hidden_dim,
        mi_optimizer_lr=args.mi_lr,
        mi_type='club',
        concept_loss_fn=F.binary_cross_entropy_with_logits,
        target_loss_fn=F.cross_entropy,
        alpha=1.0,
        beta=args.beta,
        complete_intervention_weight=1.0,
        intervention_weight=0.0,
        intervention_task_loss_weight=0.0,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler='cosine',
        chosen_optim='adam',
        training_mode='sequential',
    )
    tr, va = masks['train'], masks['valid']
    # Build the nested batch structure expected by the upstream DCRM trainer.
    def loader(m, shuffle):
        # The official on_train_batch_start expects ((data, concepts), targets).
        ds = TensorDataset(torch.from_numpy(h[m].copy()),
                           torch.from_numpy(c[m].copy()),
                           torch.from_numpy(y[m].copy()).long())
        # Wrap tensors in the original DCRM input format.
        class PackedDataset(torch.utils.data.Dataset):
            # Return the number of dataset samples.
            def __len__(self): return len(ds)
            # Read one aligned image or training example.
            def __getitem__(self, i):
                x_i, c_i, y_i = ds[i]
                return ((x_i, c_i), y_i)
        return DataLoader(PackedDataset(), batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=0, drop_last=False)

    out_checkpoint = args._encoder_out / 'checkpoints'
    out_checkpoint.mkdir(parents=True, exist_ok=True)
    cb_checkpoint = ModelCheckpoint(dirpath=str(out_checkpoint), filename='best',
                                    monitor='val_loss', mode='min', save_top_k=1)
    callbacks = [cb_checkpoint]
    if args.patience > 0:
        callbacks.append(EarlyStopping(monitor='val_loss', mode='min', patience=args.patience))
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator=('gpu' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu'),
        devices=1,
        deterministic=True,
        logger=False,
        enable_progress_bar=True,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        log_every_n_steps=1,
    )
    trainer.fit(lightning, train_dataloaders=loader(tr, True), val_dataloaders=loader(va, False))
    if not cb_checkpoint.best_model_path:
        raise RuntimeError('Official D-CRM training produced no validation checkpoint.')
    # Loads ONLY original PyTorch weights from the validation-best checkpoint.
    payload = torch.load(cb_checkpoint.best_model_path, map_location='cpu', weights_only=False)
    lightning.load_state_dict(payload['state_dict'], strict=True)
    lightning.eval().to('cpu')
    return lightning, cb_checkpoint.best_model_path, float(cb_checkpoint.best_model_score), repo


# Extract DCRM concept logits and residual representations.
def extract_outputs(lightning, h, batch_size):
    import torch
    result_c, result_r, result_diag = [], [], []
    lightning.eval().to('cpu')
    with torch.no_grad():
        for pos in range(0, len(h), batch_size):
            inp = torch.from_numpy(h[pos:pos + batch_size]).float()
            # Without ground-truth concepts or diagnosis at inference.
            concept_logits, residual, target_logits = lightning(inp)
            result_c.append(concept_logits.cpu().numpy())
            result_r.append(residual.cpu().numpy())
            result_diag.append(target_logits.cpu().numpy())
    return np.concatenate(result_c).astype(np.float32), \
           np.concatenate(result_r).astype(np.float32), \
           np.concatenate(result_diag).astype(np.float32)

