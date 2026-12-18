# Notebooks

This folder presents some notebooks to reproduce and extend some results from the paper. Run them from this folder (`notebooks/`).

The notebooks use the seven final models of the paper: the logistic regression (LR), the generalized additive model (GAM), the extreme gradient boosting (XGB), the multi-layer perceptron (MLP), the location-aware versions of the XGB and the MLP (XGB-loc and MLP-loc), and the U-Net. The models are trained on all years except 2008, 2015 and 2023, and evaluated on the extreme days of these three held-out years. See [`../models/README.md`](../models/README.md) for a description of the models.

---
## 01 - Plot Events

The first notebook computes the probabilities of lightning for each hour and location of the extreme days of the test dataset (2008, 2015, 2023).

The probabilities are aggregated at the daily scale to compare the total number of hours of lightning observed during the day by ATDnet with the expected number of hours of lightning predicted during the day by each model.

They are then plotted as in the paper, with the RMSE of each model and the 1D power spectrum of each map. By default, the notebook plots the three events of the paper (Figure 8, and Figures S9 and S11 of the supplementary material); any other extreme day of the test dataset can be selected.

---
## 02 - Evaluate Models

The second notebook evaluates the models and the seasonal climatology on the 49 extreme days of the test dataset with the five metrics of the paper: ROC-AUC, PR-AUC, Dice, FBSS and Deviance. It reproduces the "Tail" columns of Table 2 in the paper.

---
## 03 - Interpretability

The third notebook is a quick look at one interpretability method used in the paper: the saliency maps of the U-Net.
The notebook computes the saliency map for a given event, at a given time and a given location.
It is possible to change the event, the time and the location to see how the saliency maps change.
