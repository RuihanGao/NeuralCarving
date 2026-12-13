"""Normal VAE input adapter; strict frozen split, no fallback samples/filtering."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .sparse_voxel_pbr import SparseVoxelPbrDataset
from ..modules import sparse as sp


class NormalVaeDataset(Dataset):
    resolution = 1024
    value_range = (-1, 1)
    layout = dict(residual=slice(0,3), dummy=slice(3,5), alpha=slice(5,6))
    collate_fn = staticmethod(SparseVoxelPbrDataset.collate_fn)

    def __init__(self, root, split='train', uids=None):
        self.root=Path(root)
        manifest=json.loads((self.root/'prepared.json').read_text())
        membership=json.loads((self.root/'split.json').read_text())[split]
        if (self.root/'eligibility.json').exists():
            from tools.train.normal_vae_v1_policy import load_eligibility
            membership=load_eligibility(self.root)[split]
        if uids is not None:
            if not set(uids)<=set(membership):
                raise ValueError('requested UID outside frozen split')
            membership=list(uids)
        by_uid={r['uid']:r for r in manifest['assets']}
        self.records=[by_uid[u] for u in membership]
        self.loads=[r['active_voxels'] for r in self.records]
        self.instances=[(str(self.root),r['uid']) for r in self.records]
        self.with_mesh=True

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        r=self.records[index]
        with np.load(r['cache'],allow_pickle=False) as a:
            coords=torch.from_numpy(a['coords'].copy()).int()
            features=torch.from_numpy(a['features'].copy()).float()
            mesh={key:torch.from_numpy(a[key].copy()) for key in ('vertices','faces','normals','tangents','uvs')}
        if len(coords)!=r['active_voxels']:
            raise ValueError('cached voxel count differs from eligibility metadata')
        if (features.shape!=(len(coords),6) or not torch.isfinite(features).all()
                or features.abs().max()>1.00001 or torch.any(features[:,3:5]!=0)):
            raise ValueError('invalid residual six-channel features')
        if torch.any(coords<0) or torch.any(coords>=1024):
            raise ValueError('coordinates outside 1024 grid')
        mesh['texture']=torch.from_numpy(np.asarray(Image.open(r['texture']).convert('RGB')).copy()).float()/255
        x=sp.SparseTensor(features,torch.cat([torch.zeros_like(coords[:,:1]),coords],dim=1))
        return dict(x=x,mesh=[mesh],uid=[r['uid']])
