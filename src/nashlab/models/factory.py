"""Construction d'un modèle à partir de sa spécification (dict), sauvegardée dans les checkpoints."""
from .bicnn import BiCNN
from .equivariant import EquiNet

MODELS = {"bicnn": BiCNN, "equi": EquiNet}


def build_model(name, params):
    if name not in MODELS:
        raise ValueError(f"modèle inconnu : {name} (choix : {sorted(MODELS)})")
    return MODELS[name](**params)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
