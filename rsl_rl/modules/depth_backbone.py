import torch
import torch.nn as nn

from rsl_rl.utils.depth_patch_utils import build_patch_slices, num_patches_for_grid


class ProprioHistoryEncoder5(nn.Module):
    """Encode last 5 proprio frames -> 32d latent."""

    def __init__(self, n_proprio: int, output_size: int = 32, activation=nn.ELU()):
        super().__init__()
        self.n_proprio = n_proprio
        self.tsteps = 5
        hidden = 128
        self.mlp = nn.Sequential(
            nn.Linear(self.tsteps * n_proprio, hidden),
            activation,
            nn.Linear(hidden, output_size),
            activation,
        )

    def forward(self, hist: torch.Tensor) -> torch.Tensor:
        """hist: [B, 5, n_proprio]"""
        return self.mlp(hist.reshape(hist.shape[0], -1))


class RecurrentDepthBackbone(nn.Module):
    def __init__(self, base_backbone, env_cfg, proprio_hist_len: int = 5) -> None:
        super().__init__()
        activation = nn.ELU()
        last_activation = nn.Tanh()
        self.base_backbone = base_backbone
        self.proprio_hist_len = proprio_hist_len
        n_proprio = 49 if env_cfg is None else env_cfg.env.n_proprio
        self.proprio_hist_encoder = ProprioHistoryEncoder5(n_proprio, output_size=32, activation=activation)
        self.fuse_mlp = nn.Sequential(
            nn.Linear(64, 128),
            activation,
            nn.Linear(128, 32),
        )
        self.rnn = nn.GRU(input_size=32, hidden_size=64, batch_first=True)
        self.output_mlp = nn.Sequential(
            nn.Linear(64, 32),
            last_activation,
        )
        self.hidden_states = None
        self.n_proprio = n_proprio

    def _extract_hist(self, obs: torch.Tensor) -> torch.Tensor:
        t = self.proprio_hist_len
        return obs[:, -t * self.n_proprio :].reshape(obs.shape[0], t, self.n_proprio)

    def _encode_step_inputs(self, encoder_in: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        visual = self.base_backbone(encoder_in)
        hist_latent = self.proprio_hist_encoder(self._extract_hist(obs))
        # print(visual)
        # print(hist_latent)
        return self.fuse_mlp(torch.cat((visual, hist_latent), dim=-1))

    def forward(
        self,
        encoder_in: torch.Tensor,
        obs: torch.Tensor,
        hidden_states: torch.Tensor = None,
        masks: torch.Tensor = None,
        return_hidden: bool = False,
    ):
        """
        encoder_in: [B, H, W] for a single step or [T, B, H, W] for TBPTT.
        obs: full observation [B, obs_dim] or [T, B, obs_dim].
        masks: optional [T, B] bool reset mask applied before each sequence step.
        """
        if encoder_in.dim() == 3:
            fused = self._encode_step_inputs(encoder_in, obs)
            h0 = hidden_states if hidden_states is not None else self.hidden_states
            fused, h_out = self.rnn(fused[:, None, :], h0)
            if hidden_states is None:
                self.hidden_states = h_out
            out = self.output_mlp(fused.squeeze(1))
            if return_hidden:
                return out, h_out
            return out

        if encoder_in.dim() != 4:
            raise ValueError(
                f"RecurrentDepthBackbone expects [B,H,W] or [T,B,H,W], got {tuple(encoder_in.shape)}"
            )

        t_steps, batch_size = encoder_in.shape[:2]
        flat_encoder_in = encoder_in.reshape(t_steps * batch_size, *encoder_in.shape[2:])
        flat_obs = obs.reshape(t_steps * batch_size, obs.shape[-1])
        fused = self._encode_step_inputs(flat_encoder_in, flat_obs).reshape(t_steps, batch_size, -1)

        h = hidden_states
        if h is not None:
            h = h.contiguous()

        if masks is None:
            seq_out, h_out = self.rnn(fused.transpose(0, 1), h)
            out = self.output_mlp(seq_out).transpose(0, 1)
        else:
            outputs = []
            reset_masks = masks.to(dtype=torch.bool, device=fused.device)
            for step in range(t_steps):
                if h is not None and reset_masks[step].any():
                    h = h.clone()
                    h[:, reset_masks[step], :] = 0.0
                step_out, h = self.rnn(fused[step : step + 1].transpose(0, 1), h)
                outputs.append(step_out)
            h_out = h
            out = self.output_mlp(torch.cat(outputs, dim=1)).transpose(0, 1)

        if return_hidden:
            return out, h_out
        return out

    def detach_hidden_states(self):
        if self.hidden_states is not None:
            self.hidden_states = self.hidden_states.detach().clone()

    def reset_hidden(self, dones=None):
        if self.hidden_states is None:
            return
        if dones is None:
            self.hidden_states = None
            return
        if dones.dim() == 0:
            dones = dones.unsqueeze(0)
        if dones.any():
            self.hidden_states[:, dones, :] = 0.0


class StackDepthEncoder(nn.Module):
    def __init__(self, base_backbone, env_cfg) -> None:
        super().__init__()
        activation = nn.ELU()
        self.base_backbone = base_backbone
        n_proprio = env_cfg.env.n_proprio
        self.proprio_hist_encoder = ProprioHistoryEncoder5(n_proprio, output_size=32, activation=activation)
        self.fuse_mlp = nn.Sequential(
            nn.Linear(64, 128),
            activation,
            nn.Linear(128, 32),
        )
        self.conv1d = nn.Sequential(
            nn.Conv1d(in_channels=env_cfg.depth.buffer_len, out_channels=16, kernel_size=4, stride=2),
            activation,
            nn.Conv1d(in_channels=16, out_channels=16, kernel_size=2),
            activation,
        )
        self.mlp = nn.Sequential(nn.Linear(16 * 14, 32), activation)
        self.n_proprio = n_proprio
        self.proprio_hist_len = 5

    def forward(self, depth_image, obs):
        depth_latent = self.base_backbone(None, depth_image.flatten(0, 1))
        depth_latent = depth_latent.reshape(depth_image.shape[0], depth_image.shape[1], -1)
        depth_latent = self.conv1d(depth_latent)
        depth_latent = self.mlp(depth_latent.flatten(1, 2))
        t = self.proprio_hist_len
        hist = obs[:, -t * self.n_proprio :].reshape(obs.shape[0], t, self.n_proprio)
        hist_latent = self.proprio_hist_encoder(hist)
        return self.fuse_mlp(torch.cat((depth_latent, hist_latent), dim=-1))


class PatchDepthEncoder(nn.Module):
    """Depth [B,H,W] -> visual patch tokens [B, num_patches, d_model]."""

    def __init__(
        self,
        d_model: int = 32,
        patch_grid=(5, 5),
        height: int = 55,
        width: int = 85,
    ):
        super().__init__()
        self.d_model = d_model
        self.patch_grid = tuple(patch_grid)
        self.height = int(height)
        self.width = int(width)
        self.num_patches = num_patches_for_grid(self.patch_grid)
        self.patch_slices = build_patch_slices(self.height, self.width, self.patch_grid)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=5, padding=2),
            nn.ELU(),
            nn.Conv2d(4, 8, kernel_size=3, padding=1),
            nn.ELU(),
        )
        self.token_proj = nn.Linear(8, d_model)
        self.trust_embed = nn.Embedding(2, d_model)
        self.pos_embed = nn.Linear(2, d_model)
        n_rows, n_cols = self.patch_grid
        coords = []
        for p in range(self.num_patches):
            row = p // n_cols
            col = p % n_cols
            coords.append(
                [
                    (row + 0.5) / max(n_rows, 1),
                    (col + 0.5) / max(n_cols, 1),
                ]
            )
        self.register_buffer("patch_coords", torch.tensor(coords, dtype=torch.float32))

    def forward(self, depth: torch.Tensor, mask_patch: torch.Tensor) -> torch.Tensor:
        if depth.dim() != 3:
            raise ValueError(f"PatchDepthEncoder expects [B,H,W], got {tuple(depth.shape)}")
        feat = self.cnn(depth.unsqueeze(1))
        rows, cols = self.patch_grid
        if feat.shape[-2] % rows == 0 and feat.shape[-1] % cols == 0:
            # Same disjoint cells and row-major order; one pooling operation.
            pooled = feat.reshape(
                feat.shape[0],
                feat.shape[1],
                rows,
                feat.shape[-2] // rows,
                cols,
                feat.shape[-1] // cols,
            ).mean(dim=(3, 5))
            tokens = pooled.flatten(2).transpose(1, 2)
        else:
            # Preserve the original unequal-cell partition for other shapes.
            pooled = [feat[:, :, rs, cs].mean(dim=(2, 3)) for rs, cs in self.patch_slices]
            tokens = torch.stack(pooled, dim=1)
        tokens = self.token_proj(tokens)
        trust_idx = mask_patch.to(dtype=torch.long, device=depth.device)
        tokens = tokens + self.trust_embed(trust_idx)
        pos = self.pos_embed(self.patch_coords.to(device=depth.device, dtype=tokens.dtype))
        return tokens + pos.unsqueeze(0)


class ProprioTokenEncoder(nn.Module):
    """Flatten proprio history -> K learned tokens [B, K, d_model]."""

    def __init__(
        self,
        n_proprio: int,
        tsteps: int = 5,
        num_tokens: int = 8,
        d_model: int = 8,
        hidden_dim: int = 64,
        activation=nn.ELU(),
    ):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.d_model = int(d_model)
        in_dim = tsteps * n_proprio
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            activation,
            nn.Linear(hidden_dim, self.num_tokens * self.d_model),
            activation,
        )

    def forward(self, hist: torch.Tensor) -> torch.Tensor:
        batch_size = hist.shape[0]
        flat = self.mlp(hist.reshape(batch_size, -1))
        return flat.view(batch_size, self.num_tokens, self.d_model)


class TrustQueryNet(nn.Module):
    """Build Q from pooled proprio tokens + global/patch trust signals."""

    def __init__(self, d_model: int = 8, num_patches: int = 25, query_hidden_dim: int = 32):
        super().__init__()
        in_dim = d_model + 1 + num_patches
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, query_hidden_dim),
            nn.ELU(),
            nn.Linear(query_hidden_dim, d_model),
        )

    def forward(
        self,
        proprio_summary: torch.Tensor,
        global_trust: torch.Tensor,
        patch_trust: torch.Tensor,
    ) -> torch.Tensor:
        if global_trust.dim() == 1:
            global_trust = global_trust.unsqueeze(-1)
        x = torch.cat([proprio_summary, global_trust, patch_trust], dim=-1)
        return self.mlp(x).unsqueeze(1)


class TrustQueryFusionMHA(nn.Module):
    """Single-query multi-head attention over visual + proprio tokens."""

    def __init__(self, d_model: int = 16, n_heads: int = 2, out_dim: int = 32):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.mha = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.out_proj = nn.Identity() if d_model == out_dim else nn.Linear(d_model, out_dim)

    def forward(self, q, kv, key_padding_mask=None, return_attn=False):
        ctx, attn_weights = self.mha(
            q,
            kv,
            kv,
            key_padding_mask=key_padding_mask,
            need_weights=return_attn,
            average_attn_weights=True,
        )
        context = self.out_proj(ctx.squeeze(1))
        if return_attn:
            if attn_weights.dim() == 3:
                attn_weights = attn_weights.squeeze(1)
            return context, attn_weights
        return context


class CNNDepthTokenEncoder(nn.Module):
    """Depth [B,H,W] -> CNN visual tokens [B, grid_h*grid_w, d_model]."""

    def __init__(
        self,
        d_model: int = 32,
        token_grid=(4, 4),
        in_channels: int = 1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.token_grid = tuple(token_grid)
        self.num_tokens = int(self.token_grid[0] * self.token_grid[1])
        activation = nn.ELU()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5),
            nn.MaxPool2d(kernel_size=2, stride=2),
            activation,
            nn.Conv2d(32, 64, kernel_size=3),
            activation,
        )
        self.pool = nn.AdaptiveAvgPool2d(self.token_grid)
        self.token_proj = nn.Linear(64, self.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, self.d_model))

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        if depth.dim() != 3:
            raise ValueError(f"CNNDepthTokenEncoder expects [B,H,W], got {tuple(depth.shape)}")
        feat = self.cnn(depth.unsqueeze(1))
        feat = self.pool(feat)
        tokens = feat.flatten(2).transpose(1, 2)
        return self.token_proj(tokens) + self.pos_embed


class RecurrentDepthBackboneAttention(nn.Module):
    """CNN visual tokens + trust-query attention + GRU temporal head."""

    def __init__(
        self,
        env_cfg,
        proprio_hist_len: int = 5,
        d_model: int = 32,
        n_heads: int = 4,
        num_patches: int = 25,
        cnn_token_grid=(4, 4),
        proprio_num_tokens: int = 4,
        proprio_hidden_dim: int = 128,
        query_hidden_dim: int = 64,
        gru_hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        activation = nn.ELU()
        last_activation = nn.Tanh()
        self.fusion_type = "Attention"
        self.proprio_hist_len = proprio_hist_len
        self.num_patches = int(num_patches)
        self.d_model = int(d_model)
        self.gru_hidden_dim = int(gru_hidden_dim)
        n_proprio = 49 if env_cfg is None else env_cfg.env.n_proprio
        self.n_proprio = n_proprio
        self.num_proprio_tokens = int(proprio_num_tokens)

        self.visual_token_encoder = CNNDepthTokenEncoder(
            d_model=d_model,
            token_grid=cnn_token_grid,
            in_channels=1,
        )
        self.proprio_token_encoder = ProprioTokenEncoder(
            n_proprio=n_proprio,
            tsteps=proprio_hist_len,
            num_tokens=self.num_proprio_tokens,
            d_model=d_model,
            hidden_dim=proprio_hidden_dim,
            activation=activation,
        )
        self.query_net = TrustQueryNet(
            d_model=d_model,
            num_patches=self.num_patches,
            query_hidden_dim=query_hidden_dim,
        )
        self.fusion = TrustQueryFusionMHA(d_model=d_model, n_heads=n_heads, out_dim=32)
        self.rnn = nn.GRU(input_size=32, hidden_size=self.gru_hidden_dim, batch_first=True)
        self.output_mlp = nn.Sequential(
            nn.Linear(self.gru_hidden_dim, 32),
            last_activation,
        )
        self.hidden_states = None

    def _extract_hist(self, obs: torch.Tensor) -> torch.Tensor:
        t = self.proprio_hist_len
        return obs[:, -t * self.n_proprio :].reshape(obs.shape[0], t, self.n_proprio)

    def _encode_step_inputs(
        self,
        encoder_in: torch.Tensor,
        obs: torch.Tensor,
        mask_patch: torch.Tensor = None,
        is_fullmask: torch.Tensor = None,
        return_attn: bool = False,
    ):
        batch_size = encoder_in.shape[0]
        device = encoder_in.device
        if mask_patch is None:
            mask_patch = torch.ones(batch_size, self.num_patches, dtype=torch.bool, device=device)
        if is_fullmask is None:
            is_fullmask = torch.zeros(batch_size, dtype=torch.bool, device=device)

        hist = self._extract_hist(obs)
        patch_trust = mask_patch.float()
        global_trust = (~is_fullmask).float()

        v_tok = self.visual_token_encoder(encoder_in)
        p_tok = self.proprio_token_encoder(hist)
        kv = torch.cat([v_tok, p_tok], dim=1)
        proprio_summary = p_tok.mean(dim=1)
        q = self.query_net(proprio_summary, global_trust, patch_trust)
        return self.fusion(q, kv, key_padding_mask=None, return_attn=return_attn)

    def forward(
        self,
        encoder_in: torch.Tensor,
        obs: torch.Tensor,
        mask_patch: torch.Tensor = None,
        is_fullmask: torch.Tensor = None,
        hidden_states: torch.Tensor = None,
        masks: torch.Tensor = None,
        return_hidden: bool = False,
        return_attn: bool = False,
    ):
        if encoder_in.dim() == 3:
            enc_out = self._encode_step_inputs(
                encoder_in,
                obs,
                mask_patch=mask_patch,
                is_fullmask=is_fullmask,
                return_attn=return_attn,
            )
            if return_attn:
                context, attn = enc_out
            else:
                context = enc_out
            h0 = hidden_states if hidden_states is not None else self.hidden_states
            fused, h_out = self.rnn(context[:, None, :], h0)
            if hidden_states is None:
                self.hidden_states = h_out
            out = self.output_mlp(fused.squeeze(1))
            if return_hidden and return_attn:
                return out, h_out, attn
            if return_hidden:
                return out, h_out
            if return_attn:
                return out, attn
            return out

        if encoder_in.dim() != 4:
            raise ValueError(
                f"RecurrentDepthBackboneAttention expects [B,H,W] or [T,B,H,W], got {tuple(encoder_in.shape)}"
            )

        t_steps, batch_size = encoder_in.shape[:2]
        flat_encoder_in = encoder_in.reshape(t_steps * batch_size, *encoder_in.shape[2:])
        flat_obs = obs.reshape(t_steps * batch_size, obs.shape[-1])
        flat_mask = None
        flat_fullmask = None
        if mask_patch is not None:
            flat_mask = mask_patch.reshape(t_steps * batch_size, mask_patch.shape[-1])
        if is_fullmask is not None:
            flat_fullmask = is_fullmask.reshape(t_steps * batch_size)

        enc_out = self._encode_step_inputs(
            flat_encoder_in,
            flat_obs,
            mask_patch=flat_mask,
            is_fullmask=flat_fullmask,
            return_attn=return_attn,
        )
        if return_attn:
            context_flat, attn_flat = enc_out
            context = context_flat.reshape(t_steps, batch_size, -1)
            attn = attn_flat.reshape(t_steps, batch_size, -1)
        else:
            context = enc_out.reshape(t_steps, batch_size, -1)

        h = hidden_states
        if h is not None:
            h = h.contiguous()

        if masks is None:
            seq_out, h_out = self.rnn(context.transpose(0, 1), h)
            out = self.output_mlp(seq_out).transpose(0, 1)
        else:
            outputs = []
            reset_masks = masks.to(dtype=torch.bool, device=context.device)
            for step in range(t_steps):
                if h is not None and reset_masks[step].any():
                    h = h.clone()
                    h[:, reset_masks[step], :] = 0.0
                step_out, h = self.rnn(context[step : step + 1].transpose(0, 1), h)
                outputs.append(step_out)
            h_out = h
            out = self.output_mlp(torch.cat(outputs, dim=1)).transpose(0, 1)

        if return_hidden and return_attn:
            return out, h_out, attn
        if return_hidden:
            return out, h_out
        if return_attn:
            return out, attn
        return out

    def detach_hidden_states(self):
        if self.hidden_states is not None:
            self.hidden_states = self.hidden_states.detach().clone()

    def reset_hidden(self, dones=None):
        if self.hidden_states is None:
            return
        if dones is None:
            self.hidden_states = None
            return
        if dones.dim() == 0:
            dones = dones.unsqueeze(0)
        if dones.any():
            self.hidden_states[:, dones, :] = 0.0


class RecurrentDepthBackboneTrustMHA(nn.Module):
    """Trust-query attention depth backbone + GRU temporal head (TBPTT)."""

    def __init__(
        self,
        env_cfg,
        proprio_hist_len: int = 5,
        d_model: int = 8,
        n_heads: int = 2,
        num_patches: int = 25,
        patch_grid=(5, 5),
        proprio_num_tokens: int = 8,
        proprio_hidden_dim: int = 64,
        query_hidden_dim: int = 32,
        gru_hidden_dim: int = 512,
        use_key_padding_mask: bool = True,
        height: int = 55,
        width: int = 85,
    ) -> None:
        super().__init__()
        activation = nn.ELU()
        last_activation = nn.Tanh()
        self.fusion_type = "trust_mha"
        self.proprio_hist_len = proprio_hist_len
        self.num_patches = int(num_patches)
        self.patch_grid = tuple(patch_grid)
        self.d_model = int(d_model)
        self.gru_hidden_dim = int(gru_hidden_dim)
        self.use_key_padding_mask = bool(use_key_padding_mask)
        n_proprio = 49 if env_cfg is None else env_cfg.env.n_proprio
        self.n_proprio = n_proprio
        self.num_proprio_tokens = int(proprio_num_tokens)

        self.patch_encoder = PatchDepthEncoder(
            d_model=d_model,
            patch_grid=patch_grid,
            height=height,
            width=width,
        )
        self.proprio_token_encoder = ProprioTokenEncoder(
            n_proprio=n_proprio,
            tsteps=proprio_hist_len,
            num_tokens=self.num_proprio_tokens,
            d_model=d_model,
            hidden_dim=proprio_hidden_dim,
            activation=activation,
        )
        self.query_net = TrustQueryNet(
            d_model=d_model,
            num_patches=self.num_patches,
            query_hidden_dim=query_hidden_dim,
        )
        self.fusion = TrustQueryFusionMHA(d_model=d_model, n_heads=n_heads, out_dim=32)
        self.rnn = nn.GRU(input_size=32, hidden_size=self.gru_hidden_dim, batch_first=True)
        self.output_mlp = nn.Sequential(
            nn.Linear(self.gru_hidden_dim, 32),
            last_activation,
        )
        self.hidden_states = None

    def _extract_hist(self, obs: torch.Tensor) -> torch.Tensor:
        t = self.proprio_hist_len
        return obs[:, -t * self.n_proprio :].reshape(obs.shape[0], t, self.n_proprio)

    def _visual_key_padding_mask(self, mask_patch: torch.Tensor) -> torch.Tensor:
        visual_mask = ~mask_patch
        proprio_mask = torch.zeros(
            mask_patch.shape[0],
            self.num_proprio_tokens,
            dtype=torch.bool,
            device=mask_patch.device,
        )
        return torch.cat([visual_mask, proprio_mask], dim=1)

    def _encode_step_inputs(
        self,
        encoder_in: torch.Tensor,
        obs: torch.Tensor,
        mask_patch: torch.Tensor = None,
        is_fullmask: torch.Tensor = None,
        return_attn: bool = False,
    ):
        batch_size = encoder_in.shape[0]
        device = encoder_in.device
        if mask_patch is None:
            mask_patch = torch.ones(batch_size, self.num_patches, dtype=torch.bool, device=device)
        if is_fullmask is None:
            is_fullmask = torch.zeros(batch_size, dtype=torch.bool, device=device)

        hist = self._extract_hist(obs)
        patch_trust = mask_patch.float()
        global_trust = (~is_fullmask).float()

        v_tok = self.patch_encoder(encoder_in, mask_patch)
        p_tok = self.proprio_token_encoder(hist)
        kv = torch.cat([v_tok, p_tok], dim=1)
        proprio_summary = p_tok.mean(dim=1)
        q = self.query_net(proprio_summary, global_trust, patch_trust)
        kpm = self._visual_key_padding_mask(mask_patch) if self.use_key_padding_mask else None
        return self.fusion(q, kv, key_padding_mask=kpm, return_attn=return_attn)

    def forward(
        self,
        encoder_in: torch.Tensor,
        obs: torch.Tensor,
        mask_patch: torch.Tensor = None,
        is_fullmask: torch.Tensor = None,
        hidden_states: torch.Tensor = None,
        masks: torch.Tensor = None,
        return_hidden: bool = False,
        return_attn: bool = False,
    ):
        if encoder_in.dim() == 3:
            enc_out = self._encode_step_inputs(
                encoder_in,
                obs,
                mask_patch=mask_patch,
                is_fullmask=is_fullmask,
                return_attn=return_attn,
            )
            if return_attn:
                context, attn = enc_out
            else:
                context = enc_out
            h0 = hidden_states if hidden_states is not None else self.hidden_states
            fused, h_out = self.rnn(context[:, None, :], h0)
            if hidden_states is None:
                self.hidden_states = h_out
            out = self.output_mlp(fused.squeeze(1))
            if return_hidden and return_attn:
                return out, h_out, attn
            if return_hidden:
                return out, h_out
            if return_attn:
                return out, attn
            return out

        if encoder_in.dim() != 4:
            raise ValueError(
                f"RecurrentDepthBackboneTrustMHA expects [B,H,W] or [T,B,H,W], got {tuple(encoder_in.shape)}"
            )

        t_steps, batch_size = encoder_in.shape[:2]
        flat_encoder_in = encoder_in.reshape(t_steps * batch_size, *encoder_in.shape[2:])
        flat_obs = obs.reshape(t_steps * batch_size, obs.shape[-1])
        flat_mask = None
        flat_fullmask = None
        if mask_patch is not None:
            flat_mask = mask_patch.reshape(t_steps * batch_size, mask_patch.shape[-1])
        if is_fullmask is not None:
            flat_fullmask = is_fullmask.reshape(t_steps * batch_size)

        enc_out = self._encode_step_inputs(
            flat_encoder_in,
            flat_obs,
            mask_patch=flat_mask,
            is_fullmask=flat_fullmask,
            return_attn=return_attn,
        )
        if return_attn:
            context_flat, attn_flat = enc_out
            context = context_flat.reshape(t_steps, batch_size, -1)
            attn = attn_flat.reshape(t_steps, batch_size, -1)
        else:
            context = enc_out.reshape(t_steps, batch_size, -1)

        h = hidden_states
        if h is not None:
            h = h.contiguous()

        if masks is None:
            seq_out, h_out = self.rnn(context.transpose(0, 1), h)
            out = self.output_mlp(seq_out).transpose(0, 1)
        else:
            outputs = []
            reset_masks = masks.to(dtype=torch.bool, device=context.device)
            for step in range(t_steps):
                if h is not None:
                    # Same zero replacement and zero reset gradients, without a
                    # device-to-host decision or dynamically sized index tensor.
                    h = h.masked_fill(reset_masks[step][None, :, None], 0.0)
                step_out, h = self.rnn(context[step : step + 1].transpose(0, 1), h)
                outputs.append(step_out)
            h_out = h
            out = self.output_mlp(torch.cat(outputs, dim=1)).transpose(0, 1)

        if return_hidden and return_attn:
            return out, h_out, attn
        if return_hidden:
            return out, h_out
        if return_attn:
            return out, attn
        return out

    def detach_hidden_states(self):
        if self.hidden_states is not None:
            self.hidden_states = self.hidden_states.detach().clone()

    def reset_hidden(self, dones=None):
        if self.hidden_states is None:
            return
        if dones is None:
            self.hidden_states = None
            return
        if dones.dim() == 0:
            dones = dones.unsqueeze(0)
        if dones.any():
            self.hidden_states[:, dones, :] = 0.0


class DepthOnlyFCBackbone58x87(nn.Module):
    """55x85 depth CNN -> scan latent dim."""

    def __init__(
        self, prop_dim, scandots_output_dim, hidden_state_dim, output_activation=None, in_channels=2
    ):
        super().__init__()
        del prop_dim, hidden_state_dim  # unused, kept for call-site compatibility
        activation = nn.ELU()
        # Input [B, in_channels, 55, 85]
        self.image_compression = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=32, kernel_size=5),
            nn.MaxPool2d(kernel_size=2, stride=2),
            activation,
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
            activation,
            nn.Flatten(),
            nn.Linear(64 * 23 * 38, 128),
            activation,
            nn.Linear(128, scandots_output_dim),
        )
        if output_activation == "tanh":
            self.output_activation = nn.Tanh()
        else:
            self.output_activation = activation

    def forward(self, images: torch.Tensor):
        if images.dim() != 3:
            raise ValueError(f"DepthOnlyFCBackbone58x87 expects [B,H,W], got {tuple(images.shape)}")
        images = images.unsqueeze(1)
        latent = self.image_compression(images)
        return self.output_activation(latent)
