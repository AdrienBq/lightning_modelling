# Models

This folder contains all the models used in the notebooks.

- gam.pkl : Generalized Additive Model (GAM)
- log_reg.pkl : Logistic Regression (LR)
- mlp.pth : Multi-Layer Perceptron (MLP)
- mlp_architecture.json : hidden layers and dropout of the MLP, read by `load_mlp`
- mlp_loc.pth : location-aware Multi-Layer Perceptron (MLP-loc)
- mlp_loc_architecture.json : hidden layers, dropout and location input of the MLP-loc, read by `load_mlp`
- unet.pth : U-Net
- xgb.pkl : XGBoost (XGB)
- xgb_loc.pkl : location-aware XGBoost (XGB-loc)

They correspond to the final models, trained on the full training dataset: the 13 years of the leave-one-year-out procedure (all years except 2008, 2015 and 2023).

A lightning hour is an hour with at least 2 flashes in the grid cell, for every model.

`load_final_models(MODELS_PATH, metadata_json)` in `src/load.py` loads the 7 models, in the order of the paper.

## Location-aware models

XGB-loc and MLP-loc are the XGB and the MLP with two additional inputs: the latitude and the longitude of the grid cell, standardized over the grid (`src/location.py`). The other single grid cell models (LR, GAM, XGB, MLP) have no information on the location of the grid cell, while the U-Net has access to both the location and the spatial context. The location-aware models therefore separate the contribution of location from that of spatial context to the advantage of the U-Net (see the paper).

Their hyperparameters are tuned with the same nested cross-validation as the other models: XGB-loc uses depth 4 and 1400 trees, MLP-loc two hidden layers of 128 units.

- XGB-loc: the pickle holds only the classifier, which expects the 5 predictors, the latitude and the longitude. Wrap it with `XGBoostModel(model, use_location=True, coords=get_coord_grid(metadata_json))`.
- MLP-loc: the coordinates are stored in the checkpoint. Load it with `load_mlp(MODELS_PATH, "mlp_loc")`.

## Changes in v0.3.0

The location-aware models XGB-loc and MLP-loc are added. The other models are unchanged.

## Changes in v0.2.0

The U-Net is unchanged. The other models were retrained after the review of the paper:

- LR, GAM and XGB are trained with the lightning-hour definition above (they were trained on 3 or more flashes in v0.1.0).
- LR is an unpenalised logistic regression fitted with L-BFGS.
- XGB uses depth 3 and 1000 trees, tuned with the same nested cross-validation as the U-Net.
- The MLP hyperparameters (hidden layers, dropout, ...) are tuned in the same way. Load it with `load_mlp(MODELS_PATH, "mlp")`.
