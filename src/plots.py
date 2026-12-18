import math
import os
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.colors as mcolors
import numpy as np
import matplotlib.cm as cm
import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter
from scipy.fft import fft2, fftshift
import torch
import cmocean


# Models of the paper, in the order of the figures
MODEL_NAMES = ["LR", "GAM", "XGB", "MLP", "XGB-loc", "MLP-loc", "U-Net"]

# Crop of the domain shown on the maps (lon/lat degrees)
MAP_EXTENT = [-5, 20, 30, 55]


def whiter(color, amount=0.5):
    """The colour mixed with white (amount 0: unchanged, 1: white)."""
    rgb = np.array(mcolors.to_rgb(color))
    return mcolors.to_hex(rgb + (1 - rgb) * amount)


# Power spectrum colours: XGB and MLP take the colour of XGB-loc and MLP-loc mixed with white
LINE_COLORS = {
    "Observations": "#000000",
    "LR": "#1e9684",
    "GAM": "#4576bf",
    "XGB": whiter("#f21111"),
    "MLP": whiter("#e88831"),
    "XGB-loc": "#f21111",
    "MLP-loc": "#e88831",
    "U-Net": "#8036a8",
}

# Layout of the event figure, in inches
N_COLS = 4  # maps per row
MAP_HEIGHT = 2.45  # height of a map
GAP_X = 0.2  # between two maps of a row
GAP_Y = 0.55  # between two rows (panel titles)
SPECTRUM_WIDTH = 2.8
SPECTRUM_GAP = 0.65  # between the power spectrum and the first column (latitude labels)
COLORBAR_PAD = 0.3  # between the last column and the colour bar
MARGIN = 1.0  # around the figure (cropped by bbox_inches="tight")
RIGHT_SPACE = 4.5  # colour bar and its label
PIXEL_KM = 25.0  # grid spacing used to convert the power spectrum bins to wavenumbers


@lru_cache(maxsize=1)
def _map_aspect():
    """Width / height of a EuroPP map of MAP_EXTENT."""
    fig = plt.figure()
    ax = fig.add_subplot(projection=ccrs.EuroPP())
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    plt.close(fig)
    return (x1 - x0) / (y1 - y0)


class _NoRightEdgeLongitude(LongitudeFormatter):
    """Longitude labels without the 20°E of the right edge of the map, which would
    touch the 5°W label of the next map."""

    def __call__(self, x, pos=None):
        return "" if np.isclose(x, 20) else super().__call__(x, pos)


class LightningPlotMultiModel:
    """Event figure of the paper: power spectrum and maps of observed vs predicted lightning hours.

    ``lightning_hours`` has shape ``(1 + n_models, H, W)``: row 0 is the
    observed number of lightning hours of the day, the other rows the expected
    number of lightning hours predicted by each model, in the order of
    ``model_names`` (default ``MODEL_NAMES``, the 7 models of the paper).

    The figure has a 1-D radial power spectrum on the left (panel (a)) and the
    maps on a grid of ``N_COLS`` columns: Observations, LR, GAM, XGB (first row),
    MLP, XGB-loc, MLP-loc, U-Net (second row). Each model map shows its RMSE
    against the observations if ``full_errors`` (and ``conditionned_errors``,
    the RMSE over the cells with observed lightning) are given. Call
    ``.show()`` to render or ``.save()`` to write it to ``save_path / file_name``.
    """

    def __init__(self, lightning_hours, metadata_json, title, **kwargs):
        self.lightning_hours = lightning_hours
        self.json_metadata = metadata_json
        self.plot_title = title
        self.names = ["Observations"] + list(kwargs.get("model_names", MODEL_NAMES))
        self.save_path = kwargs.get("save_path", None)
        self.file_name = kwargs.get("file_name", "lightning_comparison.png")
        self.levels = kwargs.get("levels", None)
        self.full_errors = kwargs.get("full_errors", None)
        self.conditionned_errors = kwargs.get("conditionned_errors", None)

        if len(self.lightning_hours) != len(self.names):
            raise ValueError(
                f"lightning_hours has {len(self.lightning_hours)} maps, expected the observations "
                f"and one map per model of {self.names[1:]}"
            )
        if self.levels is None:
            self.levels = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

        self.base_colors = [
            "#FFFFFF",
            "#FFF5A6",
            "#FFE37B",
            "#FACA57",
            "#F5AD37",
            "#F08C1E",
            "#E36C16",
            "#D24D17",
            "#B33117",
            "#992015",
        ]
        self.colors = self._create_colors()
        self.cmap = ListedColormap(self.colors, "lightnings")
        self.norm = BoundaryNorm(self.levels, self.cmap.N)

        self._extract_metadata()
        self._create_figure()
        self._plot()

    def _create_colors(self):
        return np.concatenate(
            [
                np.concatenate(
                    [
                        np.linspace(cm.colors.to_rgba(c), cm.colors.to_rgba(d), 6)[:-1]
                        for (c, d) in zip(self.base_colors[:2], self.base_colors[1:3])
                    ]
                ),
                np.concatenate(
                    [
                        np.linspace(cm.colors.to_rgba(c), cm.colors.to_rgba(d), 9)[:-1]
                        for (c, d) in zip(self.base_colors[2:-1], self.base_colors[3:])
                    ]
                ),
            ]
        )

    def _extract_metadata(self):
        self.min_lat = int(float(self.json_metadata["min_latitude"]))
        self.max_lat = int(float(self.json_metadata["max_latitude"]))
        self.min_lon = int(float(self.json_metadata["min_longitude"]))
        self.max_lon = int(float(self.json_metadata["max_longitude"]))
        self.res = float(self.json_metadata["spatial_resolution"].split()[0])
        self.extent = [self.min_lon, self.max_lon, self.min_lat, self.max_lat]

        self.lon = np.arange(self.min_lon, self.max_lon + self.res, self.res)
        self.lat = np.arange(self.min_lat, self.max_lat + self.res, self.res)

    def _box(self, x, y, width, height):
        """Inches -> figure fraction."""
        return [
            x / self.fig_width,
            y / self.fig_height,
            width / self.fig_width,
            height / self.fig_height,
        ]

    def _create_figure(self):
        n_maps = len(self.names)
        n_rows = math.ceil(n_maps / N_COLS)
        map_width = MAP_HEIGHT * _map_aspect()
        maps_left = MARGIN + SPECTRUM_WIDTH + SPECTRUM_GAP
        self.maps_right = maps_left + N_COLS * map_width + (N_COLS - 1) * GAP_X
        self.maps_bottom = MARGIN
        self.maps_top = MARGIN + n_rows * MAP_HEIGHT + (n_rows - 1) * GAP_Y
        self.fig_width = self.maps_right + RIGHT_SPACE
        self.fig_height = self.maps_top + MARGIN
        self.fig = plt.figure(figsize=(self.fig_width, self.fig_height))

        self.maps = []
        for i in range(n_maps):
            row, col = divmod(i, N_COLS)
            x = maps_left + col * (map_width + GAP_X)
            y = MARGIN + (n_rows - 1 - row) * (MAP_HEIGHT + GAP_Y)
            ax = self.fig.add_axes(
                self._box(x, y, map_width, MAP_HEIGHT), projection=ccrs.EuroPP()
            )
            ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
            ax.coastlines()
            # gridline labels only on the left column and on the maps with no map below
            xformatter = _NoRightEdgeLongitude(dms=False) if col < N_COLS - 1 else None
            gls = ax.gridlines(
                draw_labels=True, linestyle="--", alpha=0.7, xformatter=xformatter
            )
            gls.top_labels = False
            gls.right_labels = False
            gls.bottom_labels = i + N_COLS >= n_maps
            gls.left_labels = col == 0
            ax.set_aspect("equal")
            self.maps.append(ax)

        # power spectrum: top aligned with the maps, bottom above the longitude labels
        bottom = MARGIN + 0.3
        self.spectrum = self.fig.add_axes(
            self._box(MARGIN, bottom, SPECTRUM_WIDTH, self.maps_top - bottom)
        )
        self.axes = [self.spectrum] + self.maps

    def _rmse_box(self, ax, text):
        ax.text(
            0.05,
            0.95,
            text,
            transform=ax.transAxes,
            fontsize=14,
            color="black",
            ha="left",
            va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9),
        )

    def _plot(self):
        power_spectrums = []
        for i, ax in enumerate(self.maps):
            lightning = self.lightning_hours[i]
            power_spectrums.append(compute_1d_power_spectrum(lightning))
            lightning_map = ax.imshow(
                lightning,
                extent=self.extent,
                origin="upper",
                cmap=self.cmap,
                norm=self.norm,
                alpha=1,
                transform=ccrs.PlateCarree(),
            )
            if i >= 1 and self.full_errors is not None:
                if self.conditionned_errors is not None:
                    self._rmse_box(
                        ax,
                        f"RMSE:\n  All: {self.full_errors[i - 1]:.2f}\n"
                        f"  Obs>0: {self.conditionned_errors[i - 1]:.2f}",
                    )
                else:
                    self._rmse_box(ax, f"RMSE: {self.full_errors[i - 1]:.2f}")

        cax = self.fig.add_axes(
            self._box(
                self.maps_right + COLORBAR_PAD,
                self.maps_bottom,
                0.3,
                self.maps_top - self.maps_bottom,
            )
        )
        cbar = self.fig.colorbar(lightning_map, cax=cax, orientation="vertical")
        cbar.set_label(
            "Number of hours of lightning", fontsize=20, rotation=270, labelpad=25
        )
        cbar.ax.tick_params(labelsize=16)

        # radial bin n -> wavenumber k = 2 pi n / (diagonal of the map in km)
        H, W = self.lightning_hours[0].shape
        diagonal_km = np.sqrt(H**2 + W**2) * PIXEL_KM
        k = 2 * np.pi * np.arange(len(power_spectrums[0])) / diagonal_km
        for name, ps in zip(self.names, power_spectrums):
            self.spectrum.plot(k, ps, label=name, color=LINE_COLORS.get(name))
        self.spectrum.legend(
            fontsize=14,
            loc="lower left",
            handlelength=1.0,
            handletextpad=0.4,
            borderpad=0.25,
            labelspacing=0.2,
            borderaxespad=0.2,
        )
        self.spectrum.set_xlabel("Wavenumber [km$^{-1}$]", fontsize=16)
        self.spectrum.set_ylabel("Power", fontsize=16)
        self.spectrum.set_yscale("log")
        self.spectrum.set_xscale("log")
        self.spectrum.set_xlim(2 * np.pi * 0.8 / diagonal_km, k[-1])
        self.spectrum.yaxis.grid(True, linestyle="--", alpha=0.7)
        self.spectrum.xaxis.grid(True, linestyle="--", alpha=0.7)

        panels = ["(a) 1D Power Spectrum"] + [
            f"({chr(ord('b') + i)}) {name}" for i, name in enumerate(self.names)
        ]
        if self.plot_title is not None:
            self.fig.text(
                0.5,
                (self.maps_top + 0.8) / self.fig_height,
                self.plot_title,
                fontsize=16,
                ha="center",
                va="top",
            )
        for ax, panel in zip(self.axes, panels):
            ax.set_title(panel, fontsize=20)

    def show(self):
        plt.show()

    def save(self, dpi=300):
        if self.save_path is None:
            raise ValueError("Save path is not specified.")
        os.makedirs(self.save_path, exist_ok=True)
        self.fig.savefig(
            Path(self.save_path) / self.file_name, bbox_inches="tight", dpi=dpi
        )
        plt.close(self.fig)


def compute_1d_power_spectrum(image):
    # Compute 2D FFT and shift zero frequency to center
    f_transform = fftshift(fft2(image))

    # Compute power spectrum (magnitude squared)
    power_spectrum = np.abs(f_transform) ** 2

    # Create a radial distance map
    y, x = np.indices(image.shape)
    center = np.array(image.shape) // 2
    r = np.sqrt((x - center[1]) ** 2 + (y - center[0]) ** 2)
    r = r.astype(np.int32)

    # Compute 1D power spectrum by averaging over rings
    tbin = np.bincount(r.ravel(), power_spectrum.ravel())
    nr = np.bincount(r.ravel())
    radial_profile = tbin / (nr + 1e-8)  # Avoid division by zero

    return radial_profile


class SaliencyPlotPaper:
    """Saliency (input-gradient) map for one model at a chosen grid point.

    Computes the gradient of the model's prediction at target cell
    ``(lat, lon)`` with respect to each input channel, and plots those
    attribution maps over the study domain — showing which predictors and
    locations most influence the prediction at that point. Uses the same domain
    extent ``[-5, 20, 30, 55]`` (lon/lat degrees) as the other map plots.
    """

    def __init__(
        self,
        input,
        model,
        metadata_json,
        lat,
        lon,
        title,
        device,
        save_path=None,
        file_name=None,
        levels=None,
    ):
        self.json_metadata = metadata_json
        self.plot_title = title
        self.save_path = save_path
        self.file_name = file_name
        self.model = model
        self.input = input
        self.lat_saliency = lat
        self.lon_saliency = lon
        self.device = device

        # self.input_names = ['lifted index', 'mixing ratio', 'relative humidity', 'convective precipitation', 'land-sea mask']
        self.input_names = ["MU_LI", "MU_MIXR", "500850_RH", "CP", "LSM"]

        if levels is None:
            self.levels = np.array(
                [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            )
        else:
            self.levels = levels
        self.base_colors = [
            "#FFFFFF",
            "#FFF5A6",
            "#FFE37B",
            "#FACA57",
            "#F5AD37",
            "#F08C1E",
            "#E36C16",
            "#D24D17",
            "#B33117",
            "#992015",
        ]
        self.colors = self._create_colors()
        self.cmap = ListedColormap(self.colors, "lightnings")
        self.norm = BoundaryNorm(self.levels, self.cmap.N)

        self._extract_metadata()
        self._create_figure()
        self._compute_saliency()
        self._plot()

    def _create_colors(self):
        return np.concatenate(
            [
                np.concatenate(
                    [
                        np.linspace(cm.colors.to_rgba(c), cm.colors.to_rgba(d), 6)[:-1]
                        for (c, d) in zip(self.base_colors[:2], self.base_colors[1:3])
                    ]
                ),
                np.concatenate(
                    [
                        np.linspace(cm.colors.to_rgba(c), cm.colors.to_rgba(d), 9)[:-1]
                        for (c, d) in zip(self.base_colors[2:-1], self.base_colors[3:])
                    ]
                ),
            ]
        )

    def _extract_metadata(self):
        self.min_lat = int(float(self.json_metadata["min_latitude"]))
        self.max_lat = int(float(self.json_metadata["max_latitude"]))
        self.min_lon = int(float(self.json_metadata["min_longitude"]))
        self.max_lon = int(float(self.json_metadata["max_longitude"]))
        self.res = float(self.json_metadata["spatial_resolution"].split()[0])
        self.extent = [self.min_lon, self.max_lon, self.min_lat, self.max_lat]

        self.lon = np.arange(self.min_lon, self.max_lon + self.res, self.res)
        self.lat = np.arange(self.min_lat, self.max_lat + self.res, self.res)

    def _compute_saliency(self):
        i = int((self.max_lat - self.lat_saliency) / self.res)
        j = int((self.lon_saliency - self.min_lon) / self.res)

        # we don't need gradients w.r.t. weights for a trained model
        for param in self.model.parameters():
            param.requires_grad = False

        # set model in eval mode
        self.model.eval()
        self.input.to(self.device)

        # we want to calculate gradient of higest score w.r.t. input
        # so set requires_grad to True for input
        self.input.requires_grad = True
        # forward pass to calculate predictions
        self.preds = self.model(self.input)
        score = self.preds[:, i, j].mean()
        print(
            "score at (lat, lon) = ({:.2f}, {:.2f}): {:.6f}".format(
                self.lat_saliency, self.lon_saliency, score.item()
            )
        )
        # backward pass to get gradients of score predicted class w.r.t. input image
        score.backward()
        # get max along channel axis
        slc = torch.abs(self.input.grad[0])
        # normalize to [0..1]
        # self.slc = (slc - slc.min())/(slc.max()-slc.min())
        self.slc = slc

    def _create_figure(self):
        self.fig = plt.figure(figsize=(10, 30))
        self.gs = self.fig.add_gridspec(6, 2, wspace=0.3)

        self.axes = []
        for i in range(6):
            for j in range(2):
                self.axes.append(
                    self.fig.add_subplot(self.gs[i, j], projection=ccrs.EuroPP())
                )
        for ax in self.axes:
            ax.set_extent([-5, 20, 30, 55], crs=ccrs.PlateCarree())
            ax.coastlines(color="grey")
            gls = ax.gridlines(
                draw_labels=True, linestyle="--", alpha=0.7, color="gray"
            )
            ax.set_aspect("equal")
            gls.top_labels = False
            gls.right_labels = False
            # ax.add_feature(cfeature.OCEAN,facecolor=(0.5,0.5,0.5))
            # ax.add_feature(cfeature.LAND)
            # ax.add_feature(cfeature.BORDERS, linestyle='-', alpha=1)

    def _plot(self):
        lightning_pred = self.preds.squeeze(1).detach().cpu().numpy()[0]
        full_saliency = torch.linalg.vector_norm(self.slc, dim=0).detach().cpu().numpy()

        max_saliency = full_saliency.max()
        saliency_norm = plt.Normalize(vmin=0, vmax=max_saliency)
        input_cmaps = [cm.RdBu_r, cm.RdBu_r, cm.RdBu_r, cmocean.cm.rain, cm.BrBG_r]

        plot_lightning = self.axes[0].imshow(
            lightning_pred,
            extent=self.extent,
            origin="upper",
            cmap=self.cmap,
            norm=self.norm,
            alpha=1,
            transform=ccrs.PlateCarree(),
        )

        # add self.saliency_lat, self.saliency_lon marker to plot_lightning
        self.axes[0].plot(
            self.lon_saliency,
            self.lat_saliency,
            marker="x",
            color="black",
            markersize=10,
            transform=ccrs.PlateCarree(),
        )

        plot_full_saliency = self.axes[1].imshow(
            full_saliency,
            extent=self.extent,
            origin="upper",
            cmap=cm.hot,
            norm=saliency_norm,
            alpha=1,
            transform=ccrs.PlateCarree(),
        )
        input_plots = []
        saliency_plots = []
        for i in range(1, 6):
            input = self.input[0, i - 1, :, :].detach().cpu().numpy()
            if i in range(1, 4):
                absolute_max = np.max(np.abs(input))
                norm = plt.Normalize(vmin=-absolute_max, vmax=absolute_max)
            else:
                norm = plt.Normalize(vmin=0, vmax=input.max())
            slc = self.slc[i - 1].detach().cpu().numpy()
            input_plots.append(
                self.axes[2 * i].imshow(
                    input,
                    extent=self.extent,
                    origin="upper",
                    cmap=input_cmaps[i - 1],
                    norm=norm,
                    alpha=1,
                    transform=ccrs.PlateCarree(),
                )
            )
            self.axes[2 * i].plot(
                self.lon_saliency,
                self.lat_saliency,
                marker="x",
                color="black",
                markersize=10,
                transform=ccrs.PlateCarree(),
            )

            saliency_plots.append(
                self.axes[2 * i + 1].imshow(
                    slc,
                    extent=self.extent,
                    origin="upper",
                    cmap=cm.hot,
                    norm=saliency_norm,
                    alpha=1,
                    transform=ccrs.PlateCarree(),
                )
            )

        # Use the first and last axes position to set the colorbars ref
        top_left_box = self.axes[0].get_position()
        top_right_box = self.axes[1].get_position()
        # bot_left_box = self.axes[-2].get_position()
        # bot_right_box = self.axes[-1].get_position()

        # Define colorbar size and position
        cbar_height = top_left_box.height
        cbar_pad = 0.01
        cbar_width = 0.02

        cbar_proba_x = top_left_box.x0 - 8 * cbar_pad
        cbar_proba_y = top_left_box.y0
        # Create colorbars axis and add the colorbar
        c_proba_ax = self.fig.add_axes(
            [cbar_proba_x, cbar_proba_y, cbar_width, cbar_height]
        )
        cbar_proba = self.fig.colorbar(
            plot_lightning, cax=c_proba_ax, orientation="vertical", ticklocation="left"
        )
        cbar_proba.set_label("Probability of lightning", fontsize=15)
        cbar_proba.ax.tick_params(labelsize=14)
        self.axes[0].set_title("(a) Lightning prediction", fontsize=18)

        cbar_saliency_left_x = top_right_box.x0 + top_right_box.width + 2 * cbar_pad
        cbar_saliency_left_y = top_right_box.y0

        c_saliency_left_ax = self.fig.add_axes(
            [cbar_saliency_left_x, cbar_saliency_left_y, cbar_width, cbar_height]
        )
        cbar_saliency_left = self.fig.colorbar(
            plot_full_saliency,
            cax=c_saliency_left_ax,
            orientation="vertical",
            ticklocation="right",
        )
        cbar_saliency_left.set_label("Total gradient", fontsize=15)
        cbar_saliency_left.ax.tick_params(labelsize=14)
        self.axes[1].set_title("(b) Total saliency map", fontsize=18)

        for i in range(1, 6):
            box1 = self.axes[2 * i].get_position()
            cbar_input_x = box1.x0 - 8 * cbar_pad
            cbar_input_y = box1.y0

            c_input_ax = self.fig.add_axes(
                [cbar_input_x, cbar_input_y, cbar_width, cbar_height]
            )
            cbar_input = self.fig.colorbar(
                input_plots[i - 1],
                cax=c_input_ax,
                orientation="vertical",
                ticklocation="left",
            )
            cbar_input.set_label(f"{self.input_names[i - 1]}", fontsize=15)
            cbar_input.ax.tick_params(labelsize=14)
            self.axes[2 * i].set_title(
                f"({chr(97 + 2 * i)}) {self.input_names[i - 1]} input", fontsize=18
            )

            box2 = self.axes[2 * i + 1].get_position()
            cbar_input_x = box2.x0 + top_right_box.width + 2 * cbar_pad
            cbar_input_y = box2.y0

            c_saliency_ax = self.fig.add_axes(
                [cbar_input_x, cbar_input_y, cbar_width, cbar_height]
            )
            cbar_saliency = self.fig.colorbar(
                plot_full_saliency,
                cax=c_saliency_ax,
                orientation="vertical",
                ticklocation="right",
            )
            cbar_saliency.set_label(f"{self.input_names[i - 1]} gradient", fontsize=15)
            cbar_saliency.ax.tick_params(labelsize=14)
            self.axes[2 * i + 1].set_title(
                f"({chr(98 + 2 * i)}) {self.input_names[i - 1]} saliency", fontsize=18
            )

        self.fig.text(0.5, 0.92, self.plot_title, fontsize=20, ha="center", va="top")
        # add legend for the marker
        # self.fig.text(0.1, 0.9, 'X: Sal
        if self.save_path is not None and self.file_name is not None:
            plt.savefig(self.save_path / self.file_name, dpi=300, bbox_inches="tight")
        plt.show()
