"""PLinter model: ESM-C (protein) + MoLFormer (ligand) with bidirectional cross-attention."""
import torch
import torch.nn as nn

from plinter.encoders import load_encoders


class AttentivePooling(nn.Module):
    """Learned weighted average over the valid (unmasked) tokens of a sequence."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.attn = nn.Linear(input_dim, 1)

    def forward(self, x, mask=None):
        # x: (batch, seq, dim), mask: (batch, seq) with 1 = valid token
        scores = self.attn(x)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(-1) == 0, -1e4)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(x * weights, dim=1)


class PLinterModel(nn.Module):
    """
    Protein-ligand interaction classifier.

    Both encoders are fine-tuned end-to-end through LoRA adapters. Protein token
    embeddings are projected to the ligand dimension, then two cross-attention
    blocks run in both directions (ligand->protein and protein->ligand). Each
    output is attentively pooled, the two vectors are concatenated and fed to
    an MLP that returns one logit per pair.
    """

    def __init__(
        self,
        protein_encoder: nn.Module,
        ligand_encoder: nn.Module,
        protein_dim: int,
        ligand_dim: int = 768,
        hidden_dim: int = 256,
        hidden_dim_2: int = 128,
        num_heads: int = 8,
        attn_dropout: float = 0.2,
        use_amp: bool = False,
    ):
        super().__init__()
        self.protein_encoder = protein_encoder
        self.ligand_encoder = ligand_encoder
        self.use_amp = use_amp

        self.protein_projection = nn.Linear(protein_dim, ligand_dim)

        # ligand queries protein
        self.cross_attention_lp = nn.MultiheadAttention(
            embed_dim=ligand_dim, num_heads=num_heads, dropout=attn_dropout, batch_first=True
        )
        # protein queries ligand
        self.cross_attention_pl = nn.MultiheadAttention(
            embed_dim=ligand_dim, num_heads=num_heads, dropout=attn_dropout, batch_first=True
        )

        self.attentive_pool_ligand = AttentivePooling(ligand_dim)
        self.attentive_pool_protein = AttentivePooling(ligand_dim)

        self.classifier = nn.Sequential(
            nn.Linear(ligand_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim_2),
            nn.LayerNorm(hidden_dim_2),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim_2, 1),
        )

    def _autocast(self, device: torch.device):
        return torch.autocast(device_type=device.type, enabled=self.use_amp and device.type == "cuda")

    def encode_protein(self, input_ids, attention_mask):
        """Per-token ESM-C embeddings (float32), shape (batch, seq, protein_dim)."""
        with self._autocast(input_ids.device):
            # ESM-C takes (sequence_tokens, sequence_id) positionally and returns `.embeddings`
            out = self.protein_encoder(input_ids, attention_mask)
        return out.embeddings.to(torch.float32)

    def encode_ligand(self, input_ids, attention_mask):
        """Per-token MoLFormer embeddings, shape (batch, seq, ligand_dim). Kept in FP32."""
        return self.ligand_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    def interact(self, ligand_emb, ligand_mask, protein_emb, protein_mask):
        """Cross-attention head on top of encoder outputs. Returns logits, shape (batch,)."""
        with self._autocast(ligand_emb.device):
            protein_emb = self.protein_projection(protein_emb)

            attn_lp, _ = self.cross_attention_lp(
                query=ligand_emb, key=protein_emb, value=protein_emb,
                key_padding_mask=protein_mask.eq(0),
            )
            pooled_lp = self.attentive_pool_ligand(attn_lp, mask=ligand_mask)

            attn_pl, _ = self.cross_attention_pl(
                query=protein_emb, key=ligand_emb, value=ligand_emb,
                key_padding_mask=ligand_mask.eq(0),
            )
            pooled_pl = self.attentive_pool_protein(attn_pl, mask=protein_mask)

            logits = self.classifier(torch.cat([pooled_lp, pooled_pl], dim=-1))
        return logits.squeeze(-1).to(torch.float32)

    def forward(self, smiles_input_ids, smiles_attention_mask, protein_input_ids, protein_attention_mask):
        protein_emb = self.encode_protein(protein_input_ids, protein_attention_mask)
        ligand_emb = self.encode_ligand(smiles_input_ids, smiles_attention_mask)
        return self.interact(ligand_emb, smiles_attention_mask, protein_emb, protein_attention_mask)


# ── construction & checkpoints ─────────────────────────────────────────────

ENCODER_PREFIXES = ("protein_encoder.", "ligand_encoder.")

# Attribute names used by the original research code (ProteinLigandInteractionModelDual_ESMC)
LEGACY_KEY_MAP = {"esm2.": "protein_encoder.", "smiles_model.": "ligand_encoder."}


def build_model(config: dict, device="cpu"):
    """Load pretrained encoders (with fresh LoRA adapters) and build the model.

    Returns (model, protein_tokenizer, ligand_tokenizer).
    """
    protein_encoder, protein_tok, ligand_encoder, ligand_tok, protein_dim = load_encoders(config)
    m = config["model"]
    model = PLinterModel(
        protein_encoder=protein_encoder,
        ligand_encoder=ligand_encoder,
        protein_dim=protein_dim,
        ligand_dim=m.get("ligand_dim", 768),
        hidden_dim=m["hidden_dim"],
        hidden_dim_2=m["hidden_dim_2"],
        num_heads=m["num_heads"],
        attn_dropout=m["attn_dropout"],
        use_amp=config["training"].get("mixed_precision", False),
    )
    return model.to(device), protein_tok, ligand_tok


def _is_stored(key: str) -> bool:
    """Whether a state-dict entry is saved in checkpoints.

    Frozen pretrained encoder weights are skipped (they are reloaded from the pretrained
    models). Stored: the head, the LoRA adapters and MoLFormer's random-feature buffers
    (`feature_map.weight`), which fix its attention approximation at inference time.
    """
    return not key.startswith(ENCODER_PREFIXES) or "lora_" in key or "feature_map" in key


def trainable_state_dict(model: nn.Module) -> dict:
    """State dict without the frozen pretrained encoder weights (keeps saved models small)."""
    return {k: v for k, v in model.state_dict().items() if _is_stored(k)}


def save_checkpoint(model: nn.Module, path, config: dict):
    torch.save({"state_dict": trainable_state_dict(model), "config": config}, path)


def load_weights(model: nn.Module, state_dict: dict):
    """Load a full or trainable-only state dict (also accepts legacy research-code checkpoints)."""
    remapped = {}
    for k, v in state_dict.items():
        for old, new in LEGACY_KEY_MAP.items():
            if k.startswith(old):
                k = new + k[len(old):]
                break
        remapped[k] = v

    missing, unexpected = model.load_state_dict(remapped, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected[:5]} ...")
    bad_missing = [k for k in missing if _is_stored(k)]
    if bad_missing:
        raise RuntimeError(f"Checkpoint is missing trainable weights: {bad_missing[:5]} ...")


def load_checkpoint(path, device="cpu", config: dict | None = None):
    """Build a model from a checkpoint.

    New checkpoints store their config. Legacy checkpoints (a bare state dict from the
    research code) need `config` to be passed explicitly.
    Returns (model, protein_tokenizer, ligand_tokenizer, config).
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict, config = ckpt["state_dict"], config or ckpt["config"]
    else:
        if config is None:
            raise ValueError("Legacy checkpoint without stored config: pass --config.")
        state_dict = ckpt

    model, protein_tok, ligand_tok = build_model(config, device="cpu")
    load_weights(model, state_dict)
    return model.to(device).eval(), protein_tok, ligand_tok, config
