# -*- coding: utf-8 -*-
"""
CART-based SHAP analysis with summary, importance, and dependence plots.

This script follows vis_trajs2_cart_shap.py, but adds a mean(|SHAP value|)
importance bar beside the SHAP summary plot in each panel.
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.tree import DecisionTreeRegressor


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "axes.unicode_minus": False,
    "figure.dpi": 350,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 9,
})


def train_cart_plot_single_scatter(X, y, test_size=0.2, random_state=42, plot=True,
                                   tune=True, cv=5, param_grid=None):
    """
    Same tuned CART setup as vis_trajs2_cart_gbrt_compare.py.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    base_model = DecisionTreeRegressor(random_state=random_state)

    if tune:
        if param_grid is None:
            param_grid = {
                "max_depth": [None, 4, 6, 8, 10, 12, 16, 20],
                "min_samples_leaf": [1, 2, 5, 10, 20],
                "min_samples_split": [2, 5, 10, 20, 40],
                "ccp_alpha": [0.0, 1e-6, 1e-5, 1e-4]
            }
        cv_splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)
        search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            scoring="r2",
            cv=cv_splitter,
            n_jobs=-1,
            refit=True
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        model.cv_best_score_ = search.best_score_
        model.cv_best_params_ = search.best_params_
    else:
        model = base_model
        model.fit(X_train, y_train)
        model.cv_best_score_ = np.nan
        model.cv_best_params_ = {}

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    r2_train = r2_score(y_train, y_train_pred)
    r2_test = r2_score(y_test, y_test_pred)

    if plot:
        plt.figure(figsize=(7, 6))
        plt.scatter(y_train, y_train_pred, alpha=0.6,
                    label=f"Train (R$^2$={r2_train:.3f})")
        plt.scatter(y_test, y_test_pred, alpha=0.6,
                    label=f"Test (R$^2$={r2_test:.3f})")
        y_min = min(y.min(), y_train_pred.min(), y_test_pred.min())
        y_max = max(y.max(), y_train_pred.max(), y_test_pred.max())
        plt.plot([y_min, y_max], [y_min, y_max], "k--", linewidth=1)
        plt.xlabel("True y")
        plt.ylabel("Predicted y")
        plt.title("True vs Predicted (Train & Test)\nTuned CART Regression Tree")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    return model, (r2_train, r2_test), (y_train_pred, y_test_pred)


def compute_cart_shap_values(model, X):
    """
    Compute SHAP values for sklearn DecisionTreeRegressor.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    shap_array = np.asarray(shap_values)
    if shap_array.ndim == 3:
        shap_array = shap_array[:, :, 0]

    expected_value = explainer.expected_value
    if isinstance(expected_value, (list, np.ndarray)):
        expected_value = np.asarray(expected_value).ravel()[0]

    explanation = shap.Explanation(
        values=shap_array,
        base_values=np.repeat(expected_value, X.shape[0]),
        data=X.values,
        feature_names=list(X.columns)
    )
    return shap_array, explanation


def _normalize_feature_values(values):
    values = np.asarray(values, dtype=float)
    vmin = np.nanmin(values)
    vmax = np.nanmax(values)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or np.isclose(vmin, vmax):
        return np.full_like(values, 0.5, dtype=float)
    return (values - vmin) / (vmax - vmin)


def _style_panel_axis(ax, tick_size=9):
    ax.tick_params(axis="both", direction="in", length=4, labelsize=tick_size)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#222222")


def plot_shap_summary_importance_dependence_panel(shap_array, X, reservoir, objective, obj_name2,
                                                  var_units, save_dir, max_summary_display=None,
                                                  dpi=350, show=True):
    """
    Plot CART SHAP summary, mean(|SHAP|) importance, and dependence plots
    together in one compact panel.
    """
    n_features = len(X.columns)
    if n_features == 0:
        return

    mean_abs = np.mean(np.abs(shap_array), axis=0)
    summary_order = np.argsort(mean_abs)[::-1]
    max_summary_display = max_summary_display or n_features
    summary_order = summary_order[:max_summary_display]
    feature_labels = [var_units.get(feature, feature) for feature in X.columns]

    cmap = plt.get_cmap("coolwarm")
    rng = np.random.default_rng(0)

    fig_width = max(10.3, 2.05 * n_features + 1.65)
    fig_height = 4.95
    fig = plt.figure(figsize=(fig_width, fig_height), dpi=dpi)
    outer = fig.add_gridspec(
        2, 1,
        height_ratios=[0.72, 1.18],
        hspace=0.26
    )

    top = outer[0, 0].subgridspec(
        1, 2,
        width_ratios=[0.50, 0.45],
        wspace=0.05
    )
    ax_bee = fig.add_subplot(top[0, 0])
    right_top = top[0, 1].subgridspec(
        1, 2,
        width_ratios=[1.0, 0.035],
        wspace=0.035
    )
    ax_bar = fig.add_subplot(right_top[0, 0], sharey=ax_bee)
    cax = fig.add_subplot(right_top[0, 1])

    for row, feature_idx in enumerate(summary_order):
        feature_values = X.iloc[:, feature_idx].values
        colors = cmap(_normalize_feature_values(feature_values))
        jitter = (rng.random(X.shape[0]) - 0.5) * 0.55
        ax_bee.scatter(
            shap_array[:, feature_idx],
            row + jitter,
            c=colors,
            s=13,
            alpha=0.72,
            edgecolor="none"
        )
    ax_bee.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.7)
    ax_bee.set_yticks(np.arange(len(summary_order)))
    ax_bee.set_yticklabels([feature_labels[i] for i in summary_order])
    ax_bee.tick_params(axis="y", labelsize=12)
    ax_bee.invert_yaxis()
    ax_bee.set_xlabel("SHAP value for best {} (m$^3$/s)".format(objective), fontsize=12)
    ax_bee.xaxis.labelpad = 2
    ax_bee.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)
    _style_panel_axis(ax_bee, tick_size=9)

    importance_vals = mean_abs[summary_order]
    y_pos = np.arange(len(summary_order))
    ax_bar.barh(
        y_pos,
        importance_vals,
        color="#c93f55",
        edgecolor="#7f1d2d",
        linewidth=0.5,
        height=0.62
    )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_xlabel("mean(|SHAP value|)", fontsize=12)
    ax_bar.xaxis.labelpad = 2
    ax_bar.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)
    _style_panel_axis(ax_bar, tick_size=9)
    ax_bar.tick_params(axis="y", left=False, labelleft=False)

    bottom = outer[1, 0].subgridspec(
        1, n_features,
        width_ratios=[1] * n_features,
        wspace=0.10
    )
    axes_dep = [fig.add_subplot(bottom[0, j]) for j in range(n_features)]
    max_abs = np.nanmax(np.abs(shap_array))
    shared_ylim = (-max_abs, max_abs)

    for j, ax in enumerate(axes_dep):
        feature_name = X.columns[j]
        x_vals = X.iloc[:, j].values
        y_vals = shap_array[:, j]
        colors = cmap(_normalize_feature_values(x_vals))
        ax.scatter(
            x_vals, y_vals,
            c=colors,
            s=13,
            alpha=0.72,
            edgecolor="none"
        )
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.set_ylim(shared_ylim)
        ax.set_xlabel(var_units.get(feature_name, feature_name), fontsize=12)
        if j == 0:
            ax.set_ylabel(
                "{} release for best {} (m$^3$/s)".format(reservoir, objective),
                fontsize=10
            )
        else:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
        _style_panel_axis(ax, tick_size=9)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="vertical")
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature value", fontsize=9, labelpad=1)
    cbar.ax.tick_params(labelsize=8, length=2, pad=1)

    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.13, top=0.93)

    save_path = os.path.join(save_dir, f"SHAP_CART_{obj_name2}_summary_importance_dependence_panel.png")
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    print(f"CART SHAP summary-importance-dependence panel saved to: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def save_shap_importance_table(shap_array, X, objective, obj_name2, reservoir, save_dir):
    """
    Save mean absolute SHAP values for one objective.
    """
    importance = pd.DataFrame({
        "objective": objective,
        "objective_short": obj_name2,
        "reservoir": reservoir,
        "feature": X.columns,
        "mean_abs_shap": np.mean(np.abs(shap_array), axis=0),
        "mean_shap": np.mean(shap_array, axis=0)
    }).sort_values("mean_abs_shap", ascending=False)

    save_path = os.path.join(save_dir, f"SHAP_CART_{obj_name2}_importance.csv")
    importance.to_csv(save_path, index=False)
    return importance


var_units = {
    "h_GERD": r"$\mathrm{h}_{\mathrm{GERD}}$ (m)",
    "h_MER": r"$\mathrm{h}_{\mathrm{MER}}$ (m)",
    "h_HAD": r"$\mathrm{h}_{\mathrm{HAD}}$ (m)",
    "moy": "moy (month)",
    "qIn_GERDs": r"$\mathrm{qIn}_{\mathrm{GERD}}$ (m$^3$/s)",
    "qIn_WNs": r"$\mathrm{qIn}_{\mathrm{WN}}$ (m$^3$/s)",
    "qIn_Atbs": r"$\mathrm{qIn}_{\mathrm{Atb}}$ (m$^3$/s)",
    "qIn_DinRas": r"$\mathrm{qIn}_{\mathrm{DinRas}}$ (m$^3$/s)",
    "demandSUD1s": r"$\mathrm{demand}_{\mathrm{SUD1}}$ (m$^3$/s)",
    "demandSUD2s": r"$\mathrm{demand}_{\mathrm{SUD2}}$ (m$^3$/s)",
    "demandSUD3s": r"$\mathrm{demand}_{\mathrm{SUD3}}$ (m$^3$/s)",
    "WtHADs": r"$\mathrm{Wt}_{\mathrm{HAD}}$ (m$^3$/s)"
}

objs = [
    'HP$_{GERD}$ (GWh/month)',
    'HP$_{MER}$ (GWh/month)',
    'HP$_{HAD}$ (GWh/month)',
    '-Irr$_{HAD}$ ($^3$/s)',
    '-Irr$_{Sudan}$ (m$^3$/s)',
]
obj_names = [
    r"$\mathrm{HP}_{\mathrm{GERD}}$",
    r"$\mathrm{HP}_{\mathrm{MER}}$",
    r"$\mathrm{HP}_{\mathrm{HAD}}$",
    r"$\mathrm{Irr}_{\mathrm{HAD}}$",
    r"$\mathrm{Irr}_{\mathrm{Sudan}}$",
]
obj_names2 = ['hpGERD', 'hpMER', 'hpHAD', 'irrHAD', 'irrSUD']
reservoir_names = ['GERD', 'GERD', 'HAD', 'HAD', 'GERD']

traj_name = 'new_ori2'
save_dir0 = "figures/shap_cart_with_importance/"
os.makedirs(save_dir0, exist_ok=True)

with open('results_sels/reg_obj5_all_4M_tests_all/sel_results_bests_' + traj_name + '_obj_res.pkl', 'rb') as f:
    sel_results_bests = pickle.load(f)

X_sels = {}
y_trues = {}
y_preds = {}
X_alls = {}
n = 0

for obj in objs:
    target_key = None
    for key in sel_results_bests.keys():
        if isinstance(key, tuple) and key[0] == obj:
            target_key = key
            break
    if target_key is None:
        raise KeyError(f"Objective not found in sel_results_bests: {obj}")

    sel_results_best = sel_results_bests[target_key]
    y_true = sel_results_best['best_y_true']
    y_pred = sel_results_best['best_y_pred']
    selected_features = sel_results_best['selected_features']
    X_all = sel_results_best['Inputs']
    X_sel = X_all[selected_features]

    X_sels[n] = X_sel
    y_trues[n] = y_true
    y_preds[n] = y_pred
    X_alls[n] = X_all
    n += 1


all_importance = []
model_r2_summary = []

for k in range(0, len(objs)):
    X_sel = X_sels[k]
    y_true = y_trues[k]
    obj_name = obj_names[k]
    obj_name2 = obj_names2[k]
    reservoir_name = reservoir_names[k]

    model, (r2_train, r2_test), preds = train_cart_plot_single_scatter(X_sel, y_true, plot=False)
    y_pred_all = model.predict(X_sel)
    r2_all = r2_score(y_true, y_pred_all)
    cart_cv_r2 = getattr(model, "cv_best_score_", np.nan)
    cart_best_params = getattr(model, "cv_best_params_", {})
    print(
        "{} | reservoir={} | variables={} | CART R2 all={:.3f}, train={:.3f}, test={:.3f}, cv={:.3f} | params={}".format(
            obj_name2, reservoir_name, list(X_sel.columns),
            r2_all, r2_train, r2_test, cart_cv_r2, cart_best_params
        )
    )

    shap_array, explanation = compute_cart_shap_values(model, X_sel)
    plot_shap_summary_importance_dependence_panel(
        shap_array, X_sel,
        reservoir=reservoir_name,
        objective=obj_name,
        obj_name2=obj_name2,
        var_units=var_units,
        save_dir=save_dir0
    )

    importance = save_shap_importance_table(
        shap_array, X_sel,
        objective=obj_name,
        obj_name2=obj_name2,
        reservoir=reservoir_name,
        save_dir=save_dir0
    )
    all_importance.append(importance)

    model_r2_summary.append({
        "objective": obj_name,
        "objective_short": obj_name2,
        "reservoir": reservoir_name,
        "n_variables": len(X_sel.columns),
        "variables": "; ".join(X_sel.columns),
        "cart_r2_all": r2_all,
        "cart_r2_train": r2_train,
        "cart_r2_test": r2_test,
        "cart_cv_r2": cart_cv_r2,
        "cart_best_params": cart_best_params
    })

all_importance_df = pd.concat(all_importance, ignore_index=True)
all_importance_path = os.path.join(save_dir0, "SHAP_CART_importance_all_objectives.csv")
all_importance_df.to_csv(all_importance_path, index=False)

model_r2_summary_df = pd.DataFrame(model_r2_summary)
model_r2_summary_path = os.path.join(save_dir0, "SHAP_CART_R2_summary.csv")
model_r2_summary_df.to_csv(model_r2_summary_path, index=False)

print(f"All-objective CART SHAP importance saved to: {all_importance_path}")
print(f"CART R2 summary saved to: {model_r2_summary_path}")
