import yaml
import sys
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.font_manager import FontProperties

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append('../') 

from src.seip_package.utils.data_loading import *
from src.seip_package.utils.sensor_failure_sim import *
from src.seip_package.utils.testing import evaluate_models
from src.seip_package.utils.custom_datasets import *

EVAL_NEW = False
device = "cuda"
folder_dir = "beijing_pm25_sim"
mask_names = ["mean", "bias", "noise", "scaling"]

def plot_with_error_bars(ax, error_df, column_base_name, y_position, height=0.25, color=None, 
                         label=None, zorder=2, ecolor='black', elinewidth=1.5, capsize=3):

    column_name = f"{column_base_name}"
    error_df[column_name] = np.sqrt(error_df[column_name])
    
    bars = ax.barh(y_position, error_df[column_name], height, 
                  label=label, color=color, zorder=zorder)
    
    return bars

if EVAL_NEW:
    BENCHMARK = "bm_beipm25"

    PATH_TO_CONFS = os.path.join(project_root, "configs/beijing_pm25/")
    model_names = [f"{BENCHMARK}",
                "ft_beipm25",
                "ft_beipm25_m",
            ]

    pretrain_tasks = model_names
    pretrain_tasks = [f"{PATH_TO_CONFS}{task}.yaml" for task in pretrain_tasks]
    args = yaml.load(open(f"{PATH_TO_CONFS}{BENCHMARK}.yaml" , "r"), Loader=yaml.FullLoader)

    mean_std_yaml = yaml.load(open(f"scaling_info/{BENCHMARK}_mean_std.yaml", "r"), Loader=yaml.FullLoader)
    mean = mean_std_yaml["mean"]
    std = mean_std_yaml["std"]
    mean = torch.tensor(list(mean.values()))
    std = torch.tensor(list(std.values()))

    iid_test_dataloader = load_test_data(test_path = "../datasets/BeijingPM25Quality_csvs/Test/",
                                        batchsize = 128,
                                        columns_to_drop = args["data"]["columns_to_drop"],
                                        sequence_length = args["data"]["sequence_length"],
                                        target = args["data"]["target"],
                                        threshold = args["data"]["threshold"],
                                        threshold_value= args["data"]["threshold_value"],
                                        threshold_column = args["data"]["threshold_column"],
                                        seed = args["experiment"]["seed"],
                                        pre_sequenced=args["data"]["pre_sequenced"])

    feat_dim = next(iter(iid_test_dataloader))[0].size(2)

    bias_mult = 2.0
    noise_l = 0.8
    scaling_mult = 2

    df = evaluate_models(mask_names, iid_test_dataloader, bias_mult, noise_l, scaling_mult, pretrain_tasks, feat_dim, mean, std, device = device)
    iid_csv_path = os.path.join(folder_dir, "iid_rob_bias1_noise04_scale2.csv")
    df.to_csv(iid_csv_path)


else:

    iid_csv_path = os.path.join(folder_dir, "iid_rob_bias1_noise04_scale2.csv")
    df = pd.read_csv(iid_csv_path, index_col=0)

plot_df = df

plot_order = [
    'SO2', 'NO2', 'CO', 'O3', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM', 'no_failure'
]
plot_order = plot_order[::-1]

fig, axes = plt.subplots(1, 4, figsize=(10, 4.5), sharey=True, sharex=True, constrained_layout=True, gridspec_kw={'width_ratios': [1, 1, 1, 1]})
fig.set_facecolor('none')

datasets = [plot_df]
dataset_labels = ["Test"]
errors = ['bias', 'mean', 'noise', 'scaling']

bar_colors = {
    "bm_beipm25": (102/255, 0/255, 150/255),
    "ft_beipm25_m": (178/255, 24/255, 43/255),
    "ft_beipm25": (7/255, 147/255, 195/255)
}

bar_labels = {
    "bm_beipm25": "Baseline (no pretraining)", 
    "ft_beipm25_m": "Baseline (mean pretraining)", 
    "ft_beipm25": "Ours (mean, bias, noise pretraining)"
}

for i, (dataset, dataset_label) in enumerate(zip(datasets, dataset_labels)):
    
    for j, error in enumerate(errors):
        ax = axes[j]
        if i == 0:
            error_df = plot_df[plot_df['error'] == error]

        error_df = error_df.reindex(plot_order)
        
        y = np.arange(len(error_df.index))
        height = 0.3

        plot_with_error_bars(
            ax=ax,
            error_df=error_df, 
            column_base_name="bm_beipm25", 
            y_position=y - height,
            height=height,
            color=bar_colors["bm_beipm25"],
            label=bar_labels["bm_beipm25"],
            ecolor='black',
            elinewidth=1.5,
            capsize=2
        )
        
        plot_with_error_bars(
            ax=ax,
            error_df=error_df, 
            column_base_name="ft_beipm25_m", 
            y_position=y,
            height=height,
            color=bar_colors["ft_beipm25_m"],
            label=bar_labels["ft_beipm25_m"],
            ecolor='black',
            elinewidth=1.5,
            capsize=2
        )
        
        plot_with_error_bars(
            ax=ax,
            error_df=error_df, 
            column_base_name="ft_beipm25", 
            y_position=y + height,
            height=height,
            color=bar_colors["ft_beipm25"],
            label=bar_labels["ft_beipm25"],
            ecolor='black',
            elinewidth=1.5,
            capsize=2
        )

        ax.set_xscale('log')
        ax.grid(True, linestyle='--', alpha=0.7, zorder=0)
        
        title = f'{dataset_label} - {error.capitalize()}'
        ax.text(0.99, 0.05, title, 
            transform=ax.transAxes,
            horizontalalignment='right',
            verticalalignment='top',
            fontsize=12,
            zorder=2,
            bbox=dict(facecolor='white', 
                alpha=0.8,
                edgecolor='none',
                pad=3))
        
        ax.set_yticks(y)
        ax.set_yticklabels(error_df.index, fontsize=12)
        ax.set_facecolor('none')

        padding = 0.5 
        ax.set_ylim(
            (y[0] - 1.5 * height) - padding, 
            (y[-1] + 1.5 * height) + padding
        )
        ax.set_xlabel('RMSE (log scale)')

handles, labels = axes[0].get_legend_handles_labels()

normal_font = FontProperties(weight='normal', size=12)
bold_font = FontProperties(weight='bold', size=12)

legend = fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.55, 0.05), 
                   ncol=3, frameon=False)

for i, text in enumerate(legend.get_texts()):
    if i == 2:
        text.set_fontproperties(normal_font)
    else:
        text.set_fontproperties(normal_font)

plt.tight_layout()
fig.subplots_adjust(bottom=0.15, hspace=0.02, wspace=0.02)

fig.savefig(f"{folder_dir}/beipm25_figure.png", dpi=600, bbox_inches='tight', pad_inches=0.05)
plt.close(fig)
