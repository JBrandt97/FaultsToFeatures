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
from src.seip_package.utils.testing import evaluate_models, evaluate_models_multiple_failures
from src.seip_package.utils.custom_datasets import *

EVAL_NEW = False 
device = "cuda"
folder_dir = "coupled_errors_experiment"
mask_names = ["mean", "bias", "noise", "scaling"]

def plot_multiple_failures(df, title, save_path):
    """Plot MSE vs number of failing sensors for each model and error type"""
    
    # Model configurations
    model_configs = {
        "revs_benchmark_seed_42": {
            "color": (102/255, 0/255, 150/255),
            "label": "Baseline (no pretraining)",
            "linestyle": "-",
            "marker": "o"
        },
        "revs_m_ft_seed_42": {
            "color": (178/255, 24/255, 43/255),
            "label": "Baseline (mean pretraining)",
            "linestyle": "--",
            "marker": "s"
        },
        "revs_m_b_n_ft_seed_42": {
            "color": (7/255, 147/255, 195/255),
            "label": "Ours (mean, bias, noise pretraining)",
            "linestyle": "-.",
            "marker": "^"
        }
    }
    
    error_types = df['error_type'].unique()
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes = axes.flatten()
    
    for i, error_type in enumerate(error_types):
        ax = axes[i]
        error_df = df[df['error_type'] == error_type].copy()
        
        # Extract number of sensors failed from index
        error_df['num_failures'] = error_df.index.map(lambda x: 0 if x == 'no_failure' else int(x.split('_')[0]))
        error_df = error_df.sort_values('num_failures')
        
        # Plot each model
        for model_name, config in model_configs.items():
            mse_col = f"{model_name}_mse_bootstrapped"
            #ci_lower_col = f"{model_name}_ci_lower"
            #ci_upper_col = f"{model_name}_ci_upper"
            
            if mse_col in error_df.columns:
                x = error_df['num_failures']
                y = error_df[mse_col]
             
                ax.plot(x, y, color=config['color'], linestyle=config['linestyle'], 
                       linewidth=2, marker=config['marker'], markersize=6, 
                       label=config['label'], markerfacecolor='white', 
                       markeredgecolor=config['color'], markeredgewidth=2)

        if i == 2 or i == 3:
            ax.set_xlabel('Number of Failed Sensors', fontsize=12)
        ax.set_ylabel('MSE', fontsize=12)
        ax.set_title(f'{title} - {error_type.capitalize()} Failures', fontsize=14, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.set_xlim(left=0)
        ax.tick_params(axis='both', which='major', labelsize=10)
        
        # Only show legend on first subplot
        if i == 0:
            ax.legend(fontsize=10, frameon=True, fancybox=True, shadow=True)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

if EVAL_NEW:
    BENCHMARK = "revs_benchmark_seed_42"

    PATH_TO_CONFS = os.path.join(project_root, "configs/seeding_experiment/")
    model_names = [f"{BENCHMARK}",
                "revs_m_b_n_ft_seed_42",
                "revs_m_ft_seed_42"
            ]

    pretrain_tasks = model_names
    pretrain_tasks = [f"{PATH_TO_CONFS}{task}.yaml" for task in pretrain_tasks]
    args = yaml.load(open(f"{PATH_TO_CONFS}{BENCHMARK}.yaml" , "r"), Loader=yaml.FullLoader)

    mean_std_yaml = yaml.load(open(f"scaling_info/{BENCHMARK}_mean_std.yaml", "r"), Loader=yaml.FullLoader)
    mean = mean_std_yaml["mean"]
    std = mean_std_yaml["std"]
    mean = torch.tensor(list(mean.values()))
    std = torch.tensor(list(std.values()))

    iid_test_dataloader = load_test_data(test_path = "../datasets/REVS_Program_Vehicle_Dynamics_Database/2013_Montery_Motorsports_Reunion_Test",
                                        batchsize = 16384,
                                        columns_to_drop = args["data"]["columns_to_drop"],
                                        sequence_length = args["data"]["sequence_length"],
                                        target = args["data"]["target"],
                                        threshold_value = args["data"]["threshold_value"],
                                        threshold_column = args["data"]["threshold_column"],
                                        seed = args["experiment"]["seed"])

    ood_test_dataloader = load_test_data(test_path = "../datasets/REVS_Program_Vehicle_Dynamics_Database/2013_Targa_Sixty_Six",
                                        batchsize = 16384,
                                        columns_to_drop = args["data"]["columns_to_drop"],
                                        sequence_length = args["data"]["sequence_length"],
                                        target = args["data"]["target"],
                                        threshold_value = args["data"]["threshold_value"],
                                        threshold_column = args["data"]["threshold_column"],
                                        seed = args["experiment"]["seed"])

    feat_dim = next(iter(iid_test_dataloader))[0].size(2)

    bias_mult = 1.0
    noise_l = 0.4
    scaling_mult = 2

    # Run the multiple failures experiment
    print("Running multiple failures experiment...")
    df_multiple = evaluate_models_multiple_failures(
        mask_names=mask_names, 
        dataloader=iid_test_dataloader, 
        bias_mult=bias_mult, 
        noise_l=noise_l, 
        scaling_mult=scaling_mult, 
        pretrain_tasks=pretrain_tasks, 
        feat_dim=feat_dim, 
        mean=mean, 
        std=std, 
        max_failures=10,
        n_samples=10,  # Sample 50 combinations for each failure count
        device=device
    )
    
    df_multiple_ood = evaluate_models_multiple_failures(
        mask_names=mask_names, 
        dataloader=ood_test_dataloader, 
        bias_mult=bias_mult, 
        noise_l=noise_l, 
        scaling_mult=scaling_mult, 
        pretrain_tasks=pretrain_tasks, 
        feat_dim=feat_dim, 
        mean=mean, 
        std=std, 
        max_failures=10,
        n_samples=10,
        device=device
    )

    # Save the results
    multiple_csv_path = os.path.join(folder_dir, "iid_multiple_failures.csv")
    multiple_ood_csv_path = os.path.join(folder_dir, "ood_multiple_failures.csv")
    df_multiple.to_csv(multiple_csv_path)
    df_multiple_ood.to_csv(multiple_ood_csv_path)
    
    # Create visualizations
    plot_multiple_failures(df_multiple, "Same Track", 
                          os.path.join(folder_dir, "multiple_failures_iid.png"))
    plot_multiple_failures(df_multiple_ood, "New Track", 
                          os.path.join(folder_dir, "multiple_failures_ood.png"))

else:
    # Load existing results
    multiple_csv_path = os.path.join(folder_dir, "iid_multiple_failures.csv")
    multiple_ood_csv_path = os.path.join(folder_dir, "ood_multiple_failures.csv")
    
    if os.path.exists(multiple_csv_path):
        df_multiple = pd.read_csv(multiple_csv_path, index_col=0)
        df_multiple_ood = pd.read_csv(multiple_ood_csv_path, index_col=0)
        
        # Create visualizations
        plot_multiple_failures(df_multiple, "Same Track", 
                              os.path.join(folder_dir, "multiple_failures_iid.png"))
        plot_multiple_failures(df_multiple_ood, "New Track", 
                              os.path.join(folder_dir, "multiple_failures_ood.png"))
    else:
        print("Multiple failures data not found. Set EVAL_NEW = True to run the experiment.")