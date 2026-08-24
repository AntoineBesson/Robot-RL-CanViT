r"""Step 7 (milestone b), Part 3: the learned gaze head + its GlimpseSource.

Two things live here, shared by training, evaluation, and RL wiring:

  * `GazeHead` -- the small trainable regression head (a couple of conv layers over
    CanViT's 8x8 single-glimpse patch grid + the global CLS token) that predicts the
    2-D gripper center (row,col) in [-1,1] the Step 4b heuristic derives from
    privileged state. CanViT stays frozen; this head is the only thing that trains.

  * `LearnedGazeSource` -- implements Step 5's `GlimpseSource` protocol
    (`__call__(dict_obs, env) -> np.ndarray`), predicting the glimpse center from
    PIXELS ALONE (no privileged state at inference). It is a drop-in alternative to
    `PrivilegedGripperSource`; `vision_env.make_encoder_and_source(..., source="learned")`
    selects it. The 4 coverage glimpses and constant focus_scale are unchanged --
    only the single content-dependent center is learned.

Feature normalization stats (per-channel train mean/std) are stored as buffers, so
a loaded checkpoint reproduces training-time preprocessing exactly at inference.
"""

import numpy as np
import torch
import torch.nn as nn

from load_canvit import encode_scene, frames_to_scene


class GazeHead(nn.Module):
    """Frozen-CanViT single-glimpse features -> gripper center (row,col) in [-1,1].

    Input per frame: patches [B,64,768] (the glimpse's 8x8 spatial patch tokens --
    the spatial signal for localization) and cls [B,768] (global context). Output
    is tanh-bounded to [-1,1], matching the target's clamped range.
    """

    def __init__(self, conv_ch: int = 64, cls_hidden: int = 32, mlp_hidden: int = 128,
                 dropout: float = 0.1, patch_dim: int = 768, cls_dim: int = 768):
        super().__init__()
        # Per-channel input standardization (set from TRAIN stats; saved in state_dict).
        self.register_buffer("patch_mean", torch.zeros(patch_dim))
        self.register_buffer("patch_std", torch.ones(patch_dim))
        self.register_buffer("cls_mean", torch.zeros(cls_dim))
        self.register_buffer("cls_std", torch.ones(cls_dim))
        self.conv = nn.Sequential(
            nn.Conv2d(patch_dim, conv_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(conv_ch, conv_ch, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.cls_fc = nn.Sequential(nn.Linear(cls_dim, cls_hidden), nn.ReLU(inplace=True))
        self.head = nn.Sequential(
            nn.Linear(conv_ch + cls_hidden, mlp_hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(mlp_hidden, 2),
        )
        self.cfg = dict(conv_ch=conv_ch, cls_hidden=cls_hidden, mlp_hidden=mlp_hidden,
                        dropout=dropout, patch_dim=patch_dim, cls_dim=cls_dim)

    def set_norm_stats(self, patch_mean, patch_std, cls_mean, cls_std) -> None:
        self.patch_mean.copy_(torch.as_tensor(patch_mean, dtype=self.patch_mean.dtype))
        self.patch_std.copy_(torch.as_tensor(patch_std, dtype=self.patch_std.dtype))
        self.cls_mean.copy_(torch.as_tensor(cls_mean, dtype=self.cls_mean.dtype))
        self.cls_std.copy_(torch.as_tensor(cls_std, dtype=self.cls_std.dtype))

    def forward(self, patches: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        p = (patches - self.patch_mean) / self.patch_std          # [B,64,768]
        B, ntok, _ = p.shape
        g = int(round(ntok ** 0.5))                               # 8
        p = p.reshape(B, g, g, -1).permute(0, 3, 1, 2)            # [B,768,8,8]
        p = self.conv(p).mean(dim=(2, 3))                         # conv + global-avg-pool -> [B,conv_ch]
        c = self.cls_fc((cls - self.cls_mean) / self.cls_std)     # [B,cls_hidden]
        return torch.tanh(self.head(torch.cat([p, c], dim=1)))    # [B,2]


def compute_feature_stats(patches: np.ndarray, cls: np.ndarray, eps: float = 1e-6):
    """Per-channel mean/std over the TRAIN split. patches [Ntr,64,768], cls [Ntr,768]."""
    pf = patches.reshape(-1, patches.shape[-1]).astype(np.float32)  # [Ntr*64,768]
    cf = cls.astype(np.float32)                                     # [Ntr,768]
    return (pf.mean(0), pf.std(0) + eps, cf.mean(0), cf.std(0) + eps)


def save_gaze_checkpoint(path, model: GazeHead, config: dict, val_loss: float, epoch: int) -> None:
    torch.save({"state_dict": model.state_dict(), "head_cfg": model.cfg,
                "config": config, "val_loss": float(val_loss), "epoch": int(epoch)}, path)


def load_gaze_head(path, device) -> tuple[GazeHead, dict, dict]:
    """-> (model in eval mode on device, placement config, full checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GazeHead(**ckpt["head_cfg"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["config"], ckpt


@torch.inference_mode()
def single_glimpse_features(canvit_model, scene: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Step 3 single full-scene glimpse -> (patches [B,64,768], cls [B,768])."""
    out = encode_scene(canvit_model, scene)
    return out.local_patches, out.state.recurrent_cls.squeeze(1)


class LearnedGazeSource:
    """Milestone (b) GlimpseSource: predict the glimpse center from PIXELS.

    Reuses the shared `CanvasEncoder`'s frozen CanViT and its single shared renderer
    (the Windows single-GL-context requirement), so no second model/renderer is
    created. Renders the current frame, runs one CanViT glimpse, and returns the
    head's predicted (row,col) -- exactly what PrivilegedGripperSource returns, but
    without touching the simulator state.
    """

    def __init__(self, encoder, checkpoint_path, device=None):
        self.encoder = encoder                       # vision_env.CanvasEncoder (duck-typed)
        self.device = device or encoder.device
        self.head, self.config, _ = load_gaze_head(checkpoint_path, self.device)

    @torch.inference_mode()
    def __call__(self, dict_obs: dict, env) -> np.ndarray:
        frame = self.encoder.render(env)             # shared renderer; current state, marker synced
        scene = frames_to_scene(frame, self.device)  # [1,3,512,512]
        patches, cls = single_glimpse_features(self.encoder.model, scene)
        center = self.head(patches.float(), cls.float())[0]   # [2] (row,col)
        return center.detach().cpu().numpy().astype(np.float32)


if __name__ == "__main__":
    # Wiring smoke test: select the learned source through the Step 5 seam and drive
    # it directly on a live env, proving milestone (b) plugs in with no privileged
    # state. Deliberately targets the STABLE seam (the GlimpseSource contract +
    # make_encoder_and_source), not Step 6's in-flux wrapper/vec-env internals.
    import argparse

    from fetch_camera import make_recording_env
    from vision_env import CanvasObsConfig, make_encoder_and_source

    parser = argparse.ArgumentParser(description="Smoke-test the learned GlimpseSource via the Step 5 seam.")
    parser.add_argument("--checkpoint", default="checkpoints/step7/gaze_head_best.pt")
    parser.add_argument("--env-id", default="FetchReach-v4")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CanvasObsConfig()
    # The one-line milestone (a)->(b) swap: pick the learned source at the seam.
    encoder, source = make_encoder_and_source(cfg, device, source="learned", gaze_checkpoint=args.checkpoint)
    print(f"source = {type(source).__name__}  (privileged state used at inference: NO)")

    env = make_recording_env(args.env_id, max_steps=cfg.max_steps)
    env.reset(seed=0)
    center = source({}, env)                          # GlimpseSource contract: (dict_obs, env) -> center from pixels
    assert center.shape == (2,) and np.all(np.abs(center) <= 1.0 + 1e-3), f"center out of contract: {center}"
    print(f"predicted glimpse center (row,col) = {np.round(center, 3)}  (shape {center.shape}, range OK)")
    for _ in range(3):                                # show it tracks a moving gripper across steps
        env.step(env.action_space.sample())
        print(f"  after a random step -> center {np.round(source({}, env), 3)}")
    env.close(); encoder.close()
    print("OK -- learned GlimpseSource selected via make_encoder_and_source; produced valid centers from pixels.")
