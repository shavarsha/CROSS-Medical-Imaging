"""Fully connected adversarial disentanglement baseline for Figure 2."""
from __future__ import annotations
import copy
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

# Set reproducible neural training seeds.
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Define the fully connected residual block used by the GAN.
class DenseResidualBlock(nn.Module):
    """Feature-vector analogue of a ResNet block; NOT the paper's conv block."""
    # Initialize the model or dataset and its required parameters.
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width,width), nn.ReLU(), nn.Linear(width,width))
    # Apply the neural network to a batch.
    def forward(self, x):
        return F.relu(x + self.layers(x))


# Define the frozen-embedding GAN generator and its latent heads.
class EmbeddingGAN(nn.Module):
    """Paper's independent attribute/remaining branches adapted for 1-D embeddings."""
    # Initialize the model or dataset and its required parameters.
    def __init__(self, in_dim, concept_count=7, width=256, latent_dim=64):
        super().__init__()
        self.concept_count = concept_count
        self.latent_dim = latent_dim
        self.shared = nn.Sequential(nn.Linear(in_dim,width), nn.ReLU(),
                                    DenseResidualBlock(width))
        # Index 0 = remaining information, indices 1..K = concept branches.
        self.branches = nn.ModuleList([nn.Linear(width,latent_dim)
                                       for _ in range(concept_count+1)])
        self.decoder = nn.Sequential(nn.Linear((concept_count+1)*latent_dim,width),
                                     nn.ReLU(), DenseResidualBlock(width),
                                     DenseResidualBlock(width), nn.Linear(width,in_dim))
        # Paper: linear attribute classifiers. The same classifier is used
        # on its own branch and on unrelated branches for dispel loss.
        self.classifier_weight = nn.Parameter(torch.empty(concept_count, latent_dim))
        self.classifier_bias = nn.Parameter(torch.zeros(concept_count))
        self.apply(self._initialize)
        nn.init.xavier_uniform_(self.classifier_weight)

    # Initialize for the experiment.
    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    # Apply the neural network to a batch.
    def forward(self, h):
        trunk = self.shared(h)
        components = torch.stack([layer(trunk) for layer in self.branches], dim=1)
        # component order [z_0,z_1,...,z_K], each with latent_dim elements.
        reconstruction = self.decoder(components.flatten(1))
        # [B, K+1, K]: logits from EACH concept classifier on EACH branch.
        all_logits = torch.einsum('bjd,kd->bjk', components, self.classifier_weight)
        all_logits = all_logits + self.classifier_bias[None,None,:]
        # For true classification, classifier k examines only component z_(k+1).
        concept_logits = torch.diagonal(all_logits[:,1:,:], offset=0, dim1=1, dim2=2)
        return components, reconstruction, concept_logits, all_logits


# Define the adversarial critic.
class Critic(nn.Module):
    """WGAN-GP critic operating on embeddings instead of image pixels."""
    # Initialize the model or dataset and its required parameters.
    def __init__(self, in_dim, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim,width), nn.LeakyReLU(.2),
                                 nn.Linear(width,width//2), nn.LeakyReLU(.2),
                                 nn.Linear(width//2,1))
        self.apply(EmbeddingGAN._initialize)
    # Apply the neural network to a batch.
    def forward(self, x):
        return self.net(x).flatten()


# Compute the original concept classification and dispel losses.
def attributes_loss(concept_logits, all_logits, target):
    """Equations 2 and 3: own-label BCE, others' uniform-posterior CE.

    For binary concepts, a uniform target = [0.5,0.5] gives BCEWithLogits
    with a soft target of 0.5 (equals cross entropy of uniform categorical
    distribution over two classes). The own branch is EXCLUDED from dispel.
    The residual z_0 is INCLUDED in the dispel loss for all K concepts.
    """
    cls = F.binary_cross_entropy_with_logits(concept_logits, target)
    k = target.shape[1]
    mask = torch.ones((k+1, k), dtype=torch.bool, device=target.device)
    mask[torch.arange(1,k+1), torch.arange(k)] = False
    off_logits = all_logits[:,mask]
    dispel = F.binary_cross_entropy_with_logits(off_logits,
                                                 torch.full_like(off_logits, .5))
    return cls, dispel


# Compute the critic gradient penalty for adversarial training.
def gradient_penalty(critic, real, fake):
    """WGAN-GP equation 6, norm of critic gradient for interpolated samples."""
    eps = torch.rand(real.shape[0], 1, device=real.device)
    interpolated = (eps*real + (1-eps)*fake).requires_grad_(True)
    values = critic(interpolated)
    grads = torch.autograd.grad(values.sum(), interpolated, create_graph=True)[0]
    return ((grads.norm(2,dim=1)-1)**2).mean()


# Evaluate the GAN validation objective without updating parameters.
def validation_loss(model, standardized_h, c, valid_mask, batch_size, device):
    """Validation selection uses stable noncritic terms; critic loss shifts by epoch."""
    model.eval()
    vx = standardized_h[valid_mask]
    vy = c[valid_mask]
    total = 0.0
    with torch.no_grad():
        for start in range(0,len(vx),batch_size):
            xb = torch.from_numpy(vx[start:start+batch_size]).to(device)
            cb = torch.from_numpy(vy[start:start+batch_size]).to(device)
            _, rec, own, others = model(xb)
            cls, dispel = attributes_loss(own,others,cb)
            val = cls+dispel+F.l1_loss(rec,xb)
            total += len(xb)*float(val.detach().cpu())
    return total/len(vx)


# Train the GAN on frozen source embeddings and save the best checkpoint.
def train_model(h, c, masks, args, out, device):
    """Only TRAIN concept annotations are used for gradients; valid for checkpoint."""
    set_seed(args.seed)
    # The published model normalizes raw pixels to [-1,1]. Frozen embeddings
    # are unbounded; standardized training vectors are a necessary adaptation.
    scaler = StandardScaler().fit(h[masks['train']])
    x_all = scaler.transform(h).astype(np.float32)
    generator = EmbeddingGAN(h.shape[1], c.shape[1], args.hidden_dim,
                             args.latent_dim).to(device)
    critic = Critic(h.shape[1], args.hidden_dim).to(device)
    gen_opt = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(.5,.999))
    disc_opt = torch.optim.Adam(critic.parameters(), lr=args.lr, betas=(.5,.999))
    ds = TensorDataset(torch.from_numpy(x_all[masks['train']]),
                       torch.from_numpy(c[masks['train']]))
    train_loader = DataLoader(ds, batch_size=args.batch_size,shuffle=True,drop_last=False)
    ckpt_path = out/'best.pt'
    best_value = float('inf')
    best_epoch = 0
    bad_epochs = 0
    rows = []
    for epoch in range(1,args.epochs+1):
        generator.train()
        critic.train()
        running = {'gen':0., 'adv':0., 'recon':0., 'cls':0., 'dispel':0.,'critic':0.}
        n_seen = 0
        for xb,cb in train_loader:
            xb=xb.to(device); cb=cb.to(device)
            # Train WGAN-GP critic on real and reconstructed embeddings.
            for _ in range(args.critic_steps):
                with torch.no_grad():
                    _, fake, _, _ = generator(xb)
                disc_opt.zero_grad(set_to_none=True)
                wgan = critic(fake).mean() - critic(xb).mean()
                gp = gradient_penalty(critic,xb,fake)
                crit_loss = wgan + args.gp_weight*gp
                crit_loss.backward()
                disc_opt.step()
            # Freeze critic parameters so generator step optimizes decoder and
            # encoder, with no unwanted accumulation of critic gradients.
            for p in critic.parameters(): p.requires_grad_(False)
            gen_opt.zero_grad(set_to_none=True)
            _, reconstructed, concept_logits, all_logits = generator(xb)
            adv = -critic(reconstructed).mean()
            reconstruction = F.l1_loss(reconstructed,xb)
            cls, dispel = attributes_loss(concept_logits,all_logits,cb)
            # Paper's equation 7: four terms equally weighted by default.
            gen_loss = (args.lambda_adv*adv + args.lambda_recon*reconstruction
                        + args.lambda_cls*cls + args.lambda_dispel*dispel)
            gen_loss.backward()
            gen_opt.step()
            for p in critic.parameters(): p.requires_grad_(True)
            vals = {'gen':gen_loss,'adv':adv,'recon':reconstruction,
                    'cls':cls,'dispel':dispel,'critic':crit_loss}
            for key,val in vals.items():
                running[key] += len(xb)*float(val.detach().cpu())
            n_seen += len(xb)
        val_loss = validation_loss(generator,x_all,c,masks['valid'],args.batch_size,device)
        row = {'epoch':epoch,'valid_cls_dispel_l1':val_loss}
        row.update({key:running[key]/n_seen for key in running})
        rows.append(row)
        if np.isfinite(val_loss) and val_loss < best_value - 1e-8:
            best_value = val_loss
            best_epoch = epoch
            bad_epochs = 0
            # Save separate model, critic and preprocessing; never save paths into source.
            torch.save({'generator':copy.deepcopy(generator.state_dict()),
                        'critic':copy.deepcopy(critic.state_dict()),
                        'scaler_mean':torch.from_numpy(scaler.mean_.astype(np.float32)),
                        'scaler_scale':torch.from_numpy(scaler.scale_.astype(np.float32)),
                        'input_dim':h.shape[1], 'concept_count':c.shape[1],
                        'hidden_dim':args.hidden_dim,'latent_dim':args.latent_dim,
                        'seed':args.seed,'epoch':epoch,'valid_loss':val_loss},ckpt_path)
        else:
            bad_epochs+=1
        if epoch == 1 or epoch%10 == 0 or epoch==args.epochs:
            print(f'  epoch={epoch:03d} valid={val_loss:.5f} '
                  f'cls={row["cls"]:.4f} dispel={row["dispel"]:.4f} '
                  f'L1={row["recon"]:.4f} adv={row["adv"]:.4f}',flush=True)
        if args.patience>0 and bad_epochs>=args.patience:
            print(f'  early-stop epoch={epoch}, best={best_epoch}',flush=True)
            break
    if best_epoch==0:
        raise RuntimeError('No finite validation loss during training.')
    pd.DataFrame(rows).to_csv(out/'training_history.csv',index=False)
    print(f'  best validation epoch={best_epoch}, loss={best_value:.6f}',flush=True)
    return ckpt_path


# Restore the GAN and extract concept and residual latents.
def extract_from_checkpoint(path, h, args, device, expected_concept_count=None):
    # Model state was produced locally by this script. Compatible with
    # both recent and older torch.load versions.
    try:
        payload = torch.load(path,map_location='cpu',weights_only=True)
    except TypeError:
        payload = torch.load(path,map_location='cpu')
    k = int(payload['concept_count'])
    if (int(payload['input_dim']) != h.shape[1] or k < 1
            or (expected_concept_count is not None and k != expected_concept_count)):
        raise ValueError(f'Checkpoint input or concept dimensionality does not match data: {path}')
    model = EmbeddingGAN(int(payload['input_dim']),int(payload['concept_count']),
                         int(payload['hidden_dim']),int(payload['latent_dim'])).to(device)
    model.load_state_dict(payload['generator'],strict=True)
    model.eval()
    mean=np.asarray(payload['scaler_mean'],np.float32)
    scale=np.asarray(payload['scaler_scale'],np.float32)
    x_all=((h-mean)/scale).astype(np.float32)
    remain, concept_latents, concept_logits, recons=[],[],[],[]
    with torch.no_grad():
        for start in range(0,len(h),args.batch_size):
            xb=torch.from_numpy(x_all[start:start+args.batch_size]).to(device)
            all_z,rec,logits,_=model(xb)
            remain.append(all_z[:,0].cpu().numpy())
            concept_latents.append(all_z[:,1:].cpu().numpy())
            concept_logits.append(logits.cpu().numpy())
            recons.append(rec.cpu().numpy())
    r=np.concatenate(remain).astype(np.float32)
    z=np.concatenate(concept_latents).astype(np.float32)
    logits=np.concatenate(concept_logits).astype(np.float32)
    reconstructed=np.concatenate(recons).astype(np.float32)
    mae=float(np.abs(x_all-reconstructed).mean())
    return logits, z, r, reconstructed, payload, mae

