"""Frozen pretrained FlyVis network, advanced one 10 ms step per camera frame."""
import numpy as np
import torch
import torchvision.transforms.functional as ttf

import flyvis
from flyvis.datasets.rendering import BoxEye

FLYVIS_DT = 0.01
FADE_IN_DT = 0.02          # coarser step for the fade-in only (FlyVis allows up to 1/50 s)
T4T5 = ("T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d")
ALL = ("all",)             # every cell type of the network, in connectome order (65 types)


class HexSampler:
    """Fast, exact replacement for BoxEye(extent=15, kernel_size=13).

    BoxEye turns a (size x size) gray frame into 721 hexal values in three steps:
      1. resize the frame to 391 x 391 (bilinear)
      2. replace every pixel by the mean of its 13 x 13 neighbourhood
      3. read the 721 pixels that sit at the hexal centres
    Steps 1 and 2 are linear and act on rows and columns separately, so in one
    direction they are a single (391 x size) matrix  M = box @ resize,  and the
    whole processed image is  M @ frame @ M.T.  We only need 721 of its pixels:
    hexal i = M[y_i] @ frame @ M[x_i], where (y_i, x_i) is the hexal's centre.
    """

    def __init__(self, eye, size):
        n = int(eye.min_frame_size[0])                                        # 391
        M = self.box_matrix(n, eye.kernel_size) @ self.resize_matrix(size, n)  # (391, size)
        centres = eye.receptor_centers.numpy() + n // 2      # (721, 2): row, column in the 391 image
        self.row_weights = M[centres[:, 0]]                  # (721, size): M[y_i] of every hexal
        self.col_weights = M[centres[:, 1]]                  # (721, size): M[x_i] of every hexal

    @staticmethod
    def resize_matrix(size, n):
        """(n, size): row j = weights of the original pixels in resized pixel j.
        Built by resizing every one-hot row [0, .., 1, .., 0] with the bilinear resize
        BoxEye uses. (Resizing along the width is exact; torchvision treats
        width-1 images differently.)"""
        one_hot_rows = torch.eye(size)[:, None, None, :]     # size images of shape (1, 1, size)
        resized = ttf.resize(one_hot_rows, [1, n])           # (size, 1, 1, n)
        return resized.reshape(size, n).T.numpy()

    @staticmethod
    def box_matrix(n, k):
        """(n, n): row j averages the k pixels centred on pixel j (outside pixels count as 0)."""
        idx = np.arange(n)
        near = np.abs(idx[:, None] - idx[None, :]) <= k // 2
        return (near / k).astype(np.float32)

    def __call__(self, frame):
        """(size, size) gray frame -> (721,) hexal values.
        hexal i = row_weights[i] @ frame @ col_weights[i], for all 721 hexals at once:
        row i of (row_weights @ frame) is row_weights[i] @ frame; multiplying it by
        col_weights[i] and summing finishes the product."""
        return np.sum((self.row_weights @ frame) * self.col_weights, axis=1)


class ColumnPool:
    """Average each cell type over grid x grid square patches of the eye.

    Every neuron sits on the hexagonal column lattice at (u, v). Its patch is found from
    the lattice's Cartesian position, and the readout for (cell type, patch) is the mean
    activity of the neurons there. Most types have one neuron per column (721); Lawf1/2
    have 123, so some of their patches are empty and read 0.
    """

    def __init__(self, u, v, type_id, n_types, grid):
        x, y = u + v / 2, v * np.sqrt(3) / 2
        col = np.minimum(((x - x.min()) / np.ptp(x) * grid).astype(int), grid - 1)
        row = np.minimum(((y - y.min()) / np.ptp(y) * grid).astype(int), grid - 1)
        patch = np.unique(row * grid + col, return_inverse=True)[1].ravel()
        self.n_patches = patch.max() + 1
        self.dim = n_types * self.n_patches
        self.group = type_id * self.n_patches + patch                      # one group per (type, patch)
        count = np.bincount(self.group, minlength=self.dim)
        self.inv_count = np.where(count > 0, 1.0 / np.maximum(count, 1), 0.0).astype(np.float32)

    def __call__(self, x):
        return (np.bincount(self.group, weights=x, minlength=self.dim) * self.inv_count).astype(np.float32)


class FlyVisStepEncoder:
    def __init__(self, cell_types=T4T5, frame_size=128, model_dir="flow/0000/000", fade_in_s=1.0,
                 pool_grid=0):
        torch.set_num_threads(1)  # one encoder per env process; avoid thread oversubscription
        self.eye = BoxEye(extent=15, kernel_size=13)
        self.sampler = HexSampler(self.eye, frame_size)
        self.network = flyvis.NetworkView(flyvis.results_dir / model_dir).init_network()
        self.network.eval()
        for p in self.network.parameters():
            p.requires_grad_(False)
        self.network.clamp()
        self.params = self.network._param_api()   # frozen network: build parameters once
        self.fade_in_s = fade_in_s
        self.n_hexals = self.eye.hexals                      # 721
        nodes = self.network.connectome.nodes
        types = np.array(nodes.type[:]).astype(str)
        self.cell_types = tuple(unique_in_order(types)) if tuple(cell_types) == ALL else tuple(cell_types)
        # indices of the selected neurons in the 45,669-node activity vector, type by type
        per_type = [np.flatnonzero(types == ct) for ct in self.cell_types]
        self.node_index = torch.from_numpy(np.concatenate(per_type))
        self.pool = None
        if pool_grid:
            idx = self.node_index.numpy()
            type_id = np.concatenate([np.full(len(i), k) for k, i in enumerate(per_type)])
            self.pool = ColumnPool(np.array(nodes.u[:])[idx].astype(float), np.array(nodes.v[:])[idx].astype(float),
                                   type_id, len(self.cell_types), pool_grid)
        self.feature_dim = self.pool.dim if self.pool else len(self.node_index)
        self.state = None

    def hexals(self, frame):
        """(H, W) gray frame in [0, 1] -> (1, 1, 1, 721) FlyVis input."""
        return torch.from_numpy(self.sampler(frame).astype(np.float32))[None, None, None]

    def _run(self, hex_frames, dt, state):
        """Advance the network through (1, T, 1, 721) hexal frames; return the last state."""
        stim = self.network.stimulus
        stim.zero(1, hex_frames.shape[1])
        stim.add_input(hex_frames)
        x = stim()
        for i in range(x.shape[1]):
            state = self.network._next_state(self.params, state, x[:, i], dt)
        return state

    @torch.no_grad()
    def reset(self, frame):
        """Same as network.fade_in_state: start from rest and ramp the contrast of
        the first frame from uniform gray (0.5) to full over `fade_in_s` seconds."""
        n = int(self.fade_in_s / FADE_IN_DT)
        ramp = torch.linspace(0, 1, n)[None, :, None, None]
        frames = ramp * (self.hexals(frame) - 0.5) + 0.5            # (1, n, 1, 721)
        self.state = self._run(frames, FADE_IN_DT, self.network._initial_state(self.params, 1))
        return self._read()

    @torch.no_grad()
    def step(self, frame):
        self.state = self._run(self.hexals(frame), FLYVIS_DT, self.state)
        return self._read()

    def _read(self):
        """Activity of the selected neurons (float32), or its patch averages."""
        x = self.state.nodes.activity[0, self.node_index].numpy().astype(np.float32)
        return self.pool(x) if self.pool else x


def unique_in_order(values):
    """Unique values in order of first appearance."""
    _, first = np.unique(values, return_index=True)
    return values[np.sort(first)]
