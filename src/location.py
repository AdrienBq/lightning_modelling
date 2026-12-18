"""Location inputs of the location-aware single grid cell models (XGB-loc, MLP-loc).

XGB-loc and MLP-loc take the latitude and longitude of each grid cell, z-scored over the grid, as two inputs on top
of the 5 predictors. They are appended as channels 5 (latitude) and 6 (longitude) of the ``(C, H, W)`` maps, before
any flattening, so that every flattened row keeps the coordinates of its own cell. Column order of the flattened
inputs: MU_LI, MU_MIXR, RH_500850, cp, lsm, lat, lon.

Feature-ablation convention (SPVIM players, used by ``remove_vars`` / ``removed_features`` in ``models.py`` and
``deter_architecture.py``):

- location-unaware models: players 0-4 = the 5 predictors (``PREDICTOR_PLAYERS``);
- location-aware models: players 0-4 = the 5 predictors, player 5 = the location, i.e. latitude and longitude
  together (``LOCATION_PLAYERS``).
"""

import torch

N_PREDICTORS = 5  # MU_LI, MU_MIXR, RH_500850, cp, lsm
GRID_SHAPE = (101, 149)  # (lat, lon), rows north -> south as the input maps
PREDICTOR_PLAYERS = [[0], [1], [2], [3], [4]]
LOCATION_PLAYERS = PREDICTOR_PLAYERS + [[5, 6]]


def get_coord_grid(metadata_json, shape=GRID_SHAPE):
    """Latitude and longitude of each grid cell, each z-scored over the grid.

    Rows run north -> south (row 0 = maximum latitude), as the input maps; columns run west -> east. The coordinates
    are static, so their mean and standard deviation are the same for every model and need no scaler file.

    Args:
        metadata_json: the dataset's ``metadata.json`` (``dataset.metadata_json``).
        shape: expected ``(H, W)`` of the maps.

    Returns:
        A ``(2, H, W)`` float32 tensor: channel 0 = latitude, channel 1 = longitude.
    """
    res = float(str(metadata_json["spatial_resolution"]).split()[0])
    min_lat, max_lat = float(metadata_json["min_latitude"]), float(metadata_json["max_latitude"])
    min_lon, max_lon = float(metadata_json["min_longitude"]), float(metadata_json["max_longitude"])
    n_lat = int(round((max_lat - min_lat) / res)) + 1
    n_lon = int(round((max_lon - min_lon) / res)) + 1
    if (n_lat, n_lon) != tuple(shape):
        raise ValueError(
            f"metadata grid {n_lat} x {n_lon} ({min_lat}-{max_lat} N, {min_lon}-{max_lon} E, {res}) "
            f"differs from the maps {tuple(shape)}"
        )
    lat = max_lat - res * torch.arange(n_lat, dtype=torch.float64)
    lon = min_lon + res * torch.arange(n_lon, dtype=torch.float64)
    coords = torch.stack([lat[:, None].expand(n_lat, n_lon), lon[None, :].expand(n_lat, n_lon)])
    mean = coords.mean(dim=(1, 2), keepdim=True)
    std = ((coords - mean) ** 2).mean(dim=(1, 2), keepdim=True).sqrt()
    return ((coords - mean) / std).float()


def append_coords(x, coords):
    """Append the latitude and longitude as the last two channels: ``(..., C, H, W) -> (..., C + 2, H, W)``.

    The coordinates of a cell are given by its position ``(i, j)``, so ``x`` must hold full maps.
    """
    if tuple(x.shape[-2:]) != tuple(coords.shape[-2:]):
        raise ValueError(
            f"append_coords needs maps on the full grid {tuple(coords.shape[-2:])}, got {tuple(x.shape)}"
        )
    coords = coords.to(device=x.device, dtype=x.dtype).expand(*x.shape[:-3], -1, -1, -1)
    return torch.cat([x, coords], dim=-3)


def players_to_channels(removed_players, players):
    """Channels of the removed players (player 5 of ``LOCATION_PLAYERS``: channels 5 and 6)."""
    removed_players = [] if removed_players is None else removed_players
    if any(p not in range(len(players)) for p in removed_players):
        raise ValueError(
            f"removed players should be integers between 0 and {len(players) - 1}, got {removed_players}"
        )
    return sorted({c for p in removed_players for c in players[p]})


def n_inputs(removed_players, players):
    """Number of inputs of a model: the remaining channels, or 1 for the intercept-only model."""
    n_channels = sum(len(p) for p in players)
    return max(1, n_channels - len(players_to_channels(removed_players, players)))


def remove_players(x, removed_players, players):
    """Remove the channels of the removed players from ``x`` of shape ``(N, C, H, W)``.

    - ``None`` or empty: ``x`` unchanged.
    - some players: their channels are dropped.
    - all the players: ``x`` is replaced by a single channel of ones (the intercept-only model).
    """
    if removed_players is None or len(removed_players) == 0:
        return x
    remove = players_to_channels(removed_players, players)
    if len(set(removed_players)) == len(players):
        return torch.ones((x.size(0), 1, x.size(2), x.size(3)), device=x.device)
    keep = torch.ones(x.size(1), dtype=torch.bool, device=x.device)
    keep[remove] = False
    return x[:, keep, :, :]
