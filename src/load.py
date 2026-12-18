"""Load the final models of the paper, trained on the 13 years of the
leave-one-year-out procedure (all years except 2008, 2015 and 2023)."""

import pickle
from pathlib import Path

import torch

from src.deter_architecture import Unet, load_mlp
from src.location import get_coord_grid
from src.models import GAMModel, LogisticRegressionModel, XGBoostModel

# U-Net architecture of the final model (see the appendix of the paper)
UNET_CHANNELS = [16, 32, 64]
UNET_NUM_RESIDUAL_LAYERS = 2
RECALIBRATION = "platt_scaling"


def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_unet(models_path):
    """The U-Net, with its Platt scaling layer, in eval mode."""
    unet = Unet(
        channels=UNET_CHANNELS,
        num_residual_layers=UNET_NUM_RESIDUAL_LAYERS,
        name="unet",
        recalibration_method=RECALIBRATION,
    )
    unet.load_state_dict(
        torch.load(Path(models_path) / "unet.pth", map_location=torch.device("cpu"))
    )
    unet.eval()
    return unet


def load_final_models(models_path, metadata_json):
    """The 7 final models of the paper, in the order of its figures and tables.

    Args:
        models_path: folder of the model files (``src.common_path.MODELS_PATH``).
        metadata_json: the dataset's ``metadata.json`` (``dataset.metadata_json``),
            used to build the latitude and longitude inputs of XGB-loc.

    Returns:
        A dict ``{name: model}`` with keys LR, GAM, XGB, MLP, XGB-loc, MLP-loc,
        U-Net. Every model takes normalised inputs of shape ``(B, 5, H, W)`` and
        returns lightning probabilities of shape ``(B, H, W)``.
    """
    models_path = Path(models_path)
    coords = get_coord_grid(metadata_json)
    return {
        "LR": LogisticRegressionModel(
            model=_load_pickle(models_path / "log_reg.pkl"), name="logreg"
        ),
        "GAM": GAMModel(model=_load_pickle(models_path / "gam.pkl"), name="gam"),
        "XGB": XGBoostModel(model=_load_pickle(models_path / "xgb.pkl"), name="xgb"),
        # hidden layers, dropout and use_location are read from <name>_architecture.json
        "MLP": load_mlp(models_path, "mlp"),
        "XGB-loc": XGBoostModel(
            model=_load_pickle(models_path / "xgb_loc.pkl"),
            name="xgb_loc",
            use_location=True,
            coords=coords,
        ),
        "MLP-loc": load_mlp(models_path, "mlp_loc"),
        "U-Net": load_unet(models_path),
    }
