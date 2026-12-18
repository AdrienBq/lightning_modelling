"""PyTorch ``nn.Module`` wrappers around the paper's fitted models.

Each wrapper adapts an already-fitted estimator (scikit-learn logistic
regression, XGBoost, or pyGAM) so it can be called like a network on a batch of
gridded inputs of shape ``(B, 5, H, W)`` and returns per-pixel lightning
probabilities of shape ``(B, H, W)``.

Location-aware model (XGB-loc): ``XGBoostModel(..., use_location=True, coords=...)``
appends the latitude and longitude of each grid cell to the 5 predictors before
inference (see ``src/location.py``).

Feature-ablation convention (``remove_vars``): an optional list of SPVIM players
to ablate before inference, used for the feature importance analysis of the paper.
Players 0-4 are the 5 predictors; for the location-aware models, player 5 is the
location (latitude and longitude together).

- ``None`` or empty  -> use all the inputs.
- some players       -> drop their channels, keep the rest.
- all the players    -> replace the input with a single all-ones channel
  (a constant baseline with no real predictors).
"""

from typing import List
import torch
import torch.nn as nn
import pickle

from src.location import (
    LOCATION_PLAYERS,
    PREDICTOR_PLAYERS,
    append_coords,
    remove_players,
)


class BaselineModel(nn.Module):
    """Climatology baseline: ignores the input features and returns the
    precomputed seasonal climatology map for the requested ``season``."""

    def __init__(self, maps_dic: dict, name: str = "climatology_baseline", **kwargs):
        super().__init__()
        self.maps = nn.ParameterDict(
            {
                season: nn.Parameter(maps_dic[season], requires_grad=False)
                for season in maps_dic.keys()
            }
        )
        self.name = name
        self.save_path = kwargs.get("save_path", None)

    def forward(self, x, season=None):
        # ignore input, always return the same map
        batch_size = x.shape[0]
        return self.maps[season].expand(batch_size, *self.maps[season].shape)

    def save(self):
        if self.save_path is None:
            raise ValueError("save_path is not defined")
        with open(self.save_path / f"{self.name}.pkl", "wb") as f:
            pickle.dump(self.maps, f)


class LogisticRegressionModel(nn.Module):
    """Wraps a fitted scikit-learn ``LogisticRegression``. See the module
    docstring for the ``remove_vars`` feature-ablation convention."""

    def __init__(
        self,
        model,
        name: str = "logistic_regression",
        remove_vars: List[int] = None,
        **kwargs,
    ):
        super().__init__()
        self.model = model
        self.name = name
        self.remove_vars = remove_vars
        self.players = PREDICTOR_PLAYERS
        self.save_path = kwargs.get("save_path", None)

    def forward(self, x):
        x = remove_players(x, self.remove_vars, self.players)
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
        y_pred_flat = self.model.predict_proba(x_flat.numpy())[:, 1]
        y_pred = y_pred_flat.reshape(x.shape[0], x.shape[2], x.shape[3])
        return torch.tensor(y_pred).float()

    def save(self):
        if self.save_path is None:
            raise ValueError("save_path is not defined")
        with open(self.save_path / f"{self.name}.pkl", "wb") as f:
            pickle.dump(self.model, f)


class XGBoostModel(nn.Module):
    """Wraps a fitted XGBoost classifier. See the module docstring for the
    ``remove_vars`` feature-ablation convention.

    For the location-aware model (XGB-loc), pass ``use_location=True`` and
    ``coords = src.location.get_coord_grid(dataset.metadata_json)``: the pickle
    holds only the classifier, so the coordinates are given by the caller and
    appended to the 5 predictors as channels 5 (latitude) and 6 (longitude).
    """

    def __init__(
        self,
        model,
        name: str = "xgboost_model",
        remove_vars: List[int] = None,
        use_location: bool = False,
        coords: torch.Tensor = None,
        **kwargs,
    ):
        super().__init__()
        self.model = model
        self.name = name
        self.remove_vars = remove_vars
        self.use_location = use_location
        if use_location and coords is None:
            raise ValueError(
                "use_location needs coords = src.location.get_coord_grid(metadata_json)"
            )
        self.coords = coords
        self.players = LOCATION_PLAYERS if use_location else PREDICTOR_PLAYERS
        self.save_path = kwargs.get("save_path", None)

    def forward(self, x):
        if self.use_location:
            x = append_coords(x, self.coords)
        x = remove_players(x, self.remove_vars, self.players)
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
        y_pred_flat = self.model.predict_proba(x_flat.numpy())[:, 1]
        y_pred = y_pred_flat.reshape(x.shape[0], x.shape[2], x.shape[3])
        return torch.tensor(y_pred).float()

    def save(self):
        if self.save_path is None:
            raise ValueError("save_path is not defined")
        with open(self.save_path / f"{self.name}.pkl", "wb") as f:
            pickle.dump(self.model, f)


class GAMModel(nn.Module):
    """Wraps a fitted pyGAM model. See the module docstring for the
    ``remove_vars`` feature-ablation convention."""

    def __init__(
        self, model, name: str = "gam_model", remove_vars: List[int] = None, **kwargs
    ):
        super().__init__()
        self.model = model
        self.name = name
        self.remove_vars = remove_vars
        self.players = PREDICTOR_PLAYERS
        self.save_path = kwargs.get("save_path", None)

    def forward(self, x):
        x = remove_players(x, self.remove_vars, self.players)
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
        y_pred_flat = self.model.predict_proba(x_flat.numpy())
        y_pred = y_pred_flat.reshape(x.shape[0], x.shape[2], x.shape[3])
        return torch.tensor(y_pred).float()

    def save(self):
        if self.save_path is None:
            raise ValueError("save_path is not defined")
        with open(self.save_path / f"{self.name}.pkl", "wb") as f:
            pickle.dump(self.model, f)
