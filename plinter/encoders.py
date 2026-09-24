"""Pretrained encoders (ESM-C for proteins, MoLFormer for ligands) with LoRA adapters."""
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoTokenizer

# Hidden size of each ESM-C checkpoint (per-token embedding dimension)
ESMC_DIMS = {"esmc_300m": 960, "esmc_600m": 1152}


def apply_lora(model, target_modules, r, alpha, dropout):
    """Wrap `model` with LoRA adapters and freeze everything except the adapters."""
    lora_config = LoraConfig(
        target_modules=list(target_modules),
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="all",
    )
    model = get_peft_model(model, lora_config)
    for name, param in model.named_parameters():
        if "lora_" not in name:
            param.requires_grad = False
    return model


def load_encoders(config: dict):
    """Load fresh pretrained encoders with untrained LoRA adapters.

    Returns (protein_encoder, protein_tokenizer, ligand_encoder, ligand_tokenizer, protein_dim).
    """
    from esm.models.esmc import ESMC  # imported lazily: heavy import

    m, lora = config["model"], config["lora"]

    protein_name = m["protein_model"]
    protein_dim = m.get("protein_dim") or ESMC_DIMS.get(protein_name)
    if protein_dim is None:
        raise ValueError(f"Unknown ESM-C model '{protein_name}': set model.protein_dim in the config.")

    protein_base = ESMC.from_pretrained(protein_name)
    protein_tok = protein_base.tokenizer

    # MoLFormer ships its model code on the Hub (trust_remote_code); pin the revision so
    # upstream code updates cannot break loading or change the model.
    revision = m.get("ligand_revision")
    ligand_tok = AutoTokenizer.from_pretrained(m["ligand_model"], revision=revision, trust_remote_code=True)
    # MoLFormer's linear attention uses random features. Without deterministic_eval they are
    # redrawn on every forward pass, making even eval-mode outputs random.
    ligand_base = AutoModel.from_pretrained(
        m["ligand_model"], revision=revision, deterministic_eval=True, trust_remote_code=True
    )

    protein_encoder = apply_lora(protein_base, lora["protein_targets"], lora["r"], lora["alpha"], lora["dropout"])
    ligand_encoder = apply_lora(ligand_base, lora["ligand_targets"], lora["r"], lora["alpha"], lora["dropout"])

    return protein_encoder, protein_tok, ligand_encoder, ligand_tok, protein_dim
