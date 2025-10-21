import yaml
import os

import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from . import architectures
from .sensor_failure_sim import bias_mask_T, mean_mask_T, performance_degradation_mask_T, scaling_mask_T, linear_drift_mask_T, nonlinear_drift_mask_T, outliers_mask_T, trimming_constant_mask_T, trimming_varying_mask_T, time_varying_scaling_mask_T

# Testing interface

def evaluate_models(mask_names, dataloader, bias_mult, noise_l, scaling_mult, pretrain_tasks, feat_dim, mean, std, device="mps"):
    df = pd.DataFrame()
    for mask_name in mask_names:
        print(mask_name)
        models = {}
        for task in pretrain_tasks:
            args = yaml.load(open(task, "r"), Loader=yaml.FullLoader)
            model = load_model(args, device, epoch=50)
            models[task.split("/")[-1].split(".")[0]] = model

        res_df = eval_robustness(args["data"]["columns_to_standardize"], feat_dim=feat_dim, mask_name=mask_name, models=models, dataloader=dataloader, mean_tensor=mean, std_tensor=std, criterion=nn.MSELoss(), device=device, bias_mult=bias_mult, noise_l= noise_l, scaling_mult = scaling_mult)
        res_df["error"] = [mask_name] * len(res_df)
        df = pd.concat([df, res_df], axis=0)
    return df

# Model loading

def load_model(args, device, epoch = 50):
    # insantiate model with pretrain config model parameters
    path_to_pretrain_conf = os.path.join("../", args["pretrained_backbone"]["pretrain_config_path"])
    pt_config = yaml.load(open(path_to_pretrain_conf, "r"), Loader=yaml.FullLoader)
    model_params = pt_config["backbone"]["model_params"]
    model_params["seed"] = pt_config["experiment"]["seed"]
    model = architectures.__dict__[pt_config["backbone"]["model_name"]](**model_params).to(device)

    # instantiate finetune head with respective defined parameters
    model.output_net = architectures.__dict__[args["head"]["model_name"]](**args["head"]["model_params"]).to(device)
    # load the trained model
    checkpoint_path = os.path.join(f"../{args['experiment']['folder_path']}", f"{args['experiment']['name']}/model_checkpoints/pretrain_{epoch}_epochs")

    checkpoint = torch.load(checkpoint_path, map_location=torch.device(device)) 
    model.load_state_dict(checkpoint['model_state_dict'])
    return model

# Evaluate robustness

def eval_robustness(
    feat_names, feat_dim, mask_name, models, dataloader, mean_tensor, std_tensor, criterion, device,
    bias_mult=1, noise_l=0.4, scaling_mult=2.0, drift_mult=1.0, nonl_drift_mult=0.5, quad_mult=0.5, outlier_prob=0.05,
    trimming_damping=0.6, time_scaling_mult=1.0, outlier_range=3, trimming_bounds=1, max_drift=1, max_scaling=2.0, seq_len=20
):
    
    results_df = pd.DataFrame()
    loss_dict = {}
    loss_dict_no = {}

    for name, model in models.items():
        preds, labels, loss = run_test(model, dataloader, criterion, device, mean_tensor, std_tensor)
        # bootstrap no failure performance
        bootstrap_mean, ci_lower, ci_upper = bootstrap_testset(preds, labels, iterations=200, seed = 42)
        loss_dict_no[name + "_mse_bootstrapped"] = bootstrap_mean
        loss_dict_no[name + "_ci_lower"] = ci_lower
        loss_dict_no[name + "_ci_upper"] = ci_upper
        loss_dict_no[name] = loss

    for feature_to_mask in range(feat_dim):
        std = std_tensor[feature_to_mask]
        mean = mean_tensor[feature_to_mask]

        if mask_name == "mean":
            mask = mean_mask_T(mean=mean)
        elif mask_name == "bias":
            mask = bias_mask_T(bias=std * bias_mult)
        elif mask_name == "noise":
            mask = performance_degradation_mask_T(std=std, noise_level=noise_l)
        elif mask_name == "scaling":
            mask = scaling_mask_T(mult=scaling_mult)
        elif mask_name == "linear_drift":
            # Drift so that max drift at last step is max_drift * std
            drift_rate = drift_mult * max_drift * std / (seq_len - 1)
            mask = linear_drift_mask_T(drift_rate=drift_rate)
        elif mask_name == "nonlinear_drift":
            drift_coeff_linear = nonl_drift_mult * max_drift * std / (seq_len - 1)
            drift_coeff_quadratic = quad_mult * max_drift * std / ((seq_len - 1) ** 2)
            mask = nonlinear_drift_mask_T(drift_coeff_linear=drift_coeff_linear, drift_coeff_quadratic=drift_coeff_quadratic)
        elif mask_name == "outliers":
            mask = outliers_mask_T(
                outlier_probability=outlier_prob,
                deviation_range=(-outlier_range * std, outlier_range * std)
            )
        elif mask_name == "trimming_constant":
            mask = trimming_constant_mask_T(
                bounds=(mean - trimming_bounds * std, mean + trimming_bounds * std)
            )
        elif mask_name == "trimming_varying":
            mask = trimming_varying_mask_T(
                bounds=(mean - trimming_bounds * std, mean + trimming_bounds * std),
                damping_factor=trimming_damping
            )
        elif mask_name == "time_varying_scaling":
            # Linear interpolation from base_scaling (1.0) to max_scaling_factor over sequence
            scaling_coeff_linear = (max_scaling - 1.0) / (seq_len - 1)
            base_scaling = 1.0
            
            mask = time_varying_scaling_mask_T(
                scaling_coeff_linear=scaling_coeff_linear,
                base_scaling=base_scaling
            )

        for name, model in models.items():
            preds, labels, loss = run_test(model, dataloader, criterion, device, mean = mean_tensor, std = std_tensor, mask = mask, feature_to_mask = feature_to_mask)
            bootstrap_mean, ci_lower, ci_upper = bootstrap_testset(preds, labels, iterations=200, seed = 42)

            loss_dict[name] = loss
            loss_dict[name + "_mse_bootstrapped"] = bootstrap_mean
            loss_dict[name + "_ci_lower"] = ci_lower
            loss_dict[name + "_ci_upper"] = ci_upper

        df = pd.DataFrame(loss_dict, index=[feat_names[feature_to_mask]])
        results_df = pd.concat([results_df, df], axis = 0)

    no_failure_df = pd.DataFrame(loss_dict_no, index=["no_failure"])
    results_df_plot = pd.concat([results_df, no_failure_df], axis = 0)

    return results_df_plot

# Evaluate robustness for one model

def run_test(model, dataloader, criterion, device, mean = None, std = None, mask = None, feature_to_mask = None):

    labels = []
    preds = []
    loss = 0

    model.eval()
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            
            if mean is not None and std is not None:
                if mask is not None:
                    x = mask.apply_mask(x, feature_to_mask)
                X = torch.clone(x)
                X[:,:,:] = torch.Tensor((x[:,:,:].cpu() - mean) / std).to(device)
            else:
                X = x
            
            pred = model(X)[:,-1]

            preds += np.array(pred.cpu()).tolist()
            labels += np.array(y.cpu()).tolist()

        loss = criterion(torch.tensor(preds), torch.tensor(labels)).item()

    return preds, labels, loss

# Bootstrap testset

def bootstrap_testset(preds, labels, iterations = 200, seed = 42):
    preds = torch.tensor(preds)
    labels = torch.tensor(labels)
    
    rng = np.random.RandomState(seed=seed)
    idx = np.arange(labels.shape[0]) 
    mse = torch.nn.MSELoss()

    test_mses = []
    for i in range(iterations):
        pred_idx = rng.choice(idx, size=idx.shape[0], replace=True)
        mse_test_boot = mse(preds[pred_idx], labels[pred_idx])
        
        test_mses.append(mse_test_boot)
    bootstrap_mean = np.mean(test_mses)

    ci_lower = np.percentile(test_mses, 2.5)
    ci_upper = np.percentile(test_mses, 97.5)
    return bootstrap_mean, ci_lower, ci_upper

# coupled errors experiment ####

def evaluate_models_multiple_failures(mask_names, dataloader, bias_mult, noise_l, scaling_mult, pretrain_tasks, feat_dim, mean, std, max_failures=10, n_samples=100, device="mps"):
    """
    Evaluate model robustness with gradually increasing number of simultaneous sensor failures.
    
    Args:
        mask_names: List of failure types to test ('bias', 'noise', 'scaling', 'mean')
        dataloader: Test data loader
        bias_mult, noise_l, scaling_mult: Parameters for different failure types
        pretrain_tasks: List of model configuration paths
        feat_dim: Number of features/sensors
        mean, std: Normalization parameters
        max_failures: Maximum number of simultaneous failures to test (default: 10)
        n_samples: Number of random combinations to sample for each failure count (default: 100)
        device: Computing device
    
    Returns:
        DataFrame with results for each failure type and number of failed sensors
    """
    df = pd.DataFrame()
    
    # Load models once
    models = {}
    for task in pretrain_tasks:
        args = yaml.load(open(task, "r"), Loader=yaml.FullLoader)
        model = load_model(args, device, epoch=50)
        models[task.split("/")[-1].split(".")[0]] = model
    
    for mask_name in mask_names:
        print(f"Testing {mask_name} failures...")
        
        res_df = eval_robustness_multiple_failures(
            feat_names=args["data"]["columns_to_standardize"], 
            feat_dim=feat_dim, 
            mask_name=mask_name, 
            models=models, 
            dataloader=dataloader, 
            mean_tensor=mean, 
            std_tensor=std, 
            criterion=nn.MSELoss(), 
            device=device, 
            bias_mult=bias_mult, 
            noise_l=noise_l, 
            scaling_mult=scaling_mult,
            max_failures=max_failures,
            n_samples=n_samples
        )
        res_df["error_type"] = [mask_name] * len(res_df)
        df = pd.concat([df, res_df], axis=0)
    
    return df

def eval_robustness_multiple_failures(feat_names, feat_dim, mask_name, models, dataloader, mean_tensor, std_tensor, criterion, device, bias_mult=2, noise_l=0.4, scaling_mult=3, max_failures=10, n_samples=100):
    """
    Evaluate robustness with multiple simultaneous sensor failures.
    
    Args:
        n_samples: Number of random combinations to sample for each failure count (default: 100)
    """
    results_df = pd.DataFrame()
    
    # Test baseline (no failures)
    loss_dict_no = {}
    for name, model in models.items():
        preds, labels, loss = run_test(model, dataloader, criterion, device, mean_tensor, std_tensor)
        bootstrap_mean, ci_lower, ci_upper = bootstrap_testset(preds, labels, iterations=200, seed=42)
        loss_dict_no[name + "_mse_bootstrapped"] = bootstrap_mean
        loss_dict_no[name + "_ci_lower"] = ci_lower
        loss_dict_no[name + "_ci_upper"] = ci_upper
        loss_dict_no[name] = loss
    
    no_failure_df = pd.DataFrame(loss_dict_no, index=["no_failure"])
    results_df = pd.concat([results_df, no_failure_df], axis=0)
    
    # Test with increasing number of failures
    max_failures = min(max_failures, feat_dim)  # Can't fail more sensors than available
    
    for num_failures in range(1, max_failures + 1):
        print(f"  Testing {num_failures} simultaneous failures...")
        
        # Sample random combinations of sensors to fail
        from itertools import combinations
        import random
        
        all_combinations = list(combinations(range(feat_dim), num_failures))
        
        # If we have fewer combinations than requested samples, use all
        if len(all_combinations) <= n_samples:
            sensor_combinations = all_combinations
            print(f"    Using all {len(all_combinations)} combinations")
        else:
            # Sample n_samples random combinations
            random.seed(42)  # For reproducibility
            sensor_combinations = random.sample(all_combinations, n_samples)
            print(f"    Sampling {n_samples} out of {len(all_combinations)} combinations")
        
        # Average results across sampled combinations for this number of failures
        avg_loss_dict = {}
        
        for combination in sensor_combinations:
            loss_dict = {}
            
            # Create masks for each failure type
            masks = []
            for sensor_idx in combination:
                if mask_name == "mean":
                    mask = mean_mask_T(mean=mean_tensor[sensor_idx])
                elif mask_name == "bias":
                    mask = bias_mask_T(bias=std_tensor[sensor_idx] * bias_mult)
                elif mask_name == "noise":
                    mask = performance_degradation_mask_T(std=std_tensor[sensor_idx], noise_level=noise_l)
                elif mask_name == "scaling":
                    mask = scaling_mask_T(mult=scaling_mult)
                masks.append((mask, sensor_idx))
            
            # Test each model with this combination of failures
            for name, model in models.items():
                preds, labels, loss = run_test_multiple_masks(
                    model, dataloader, criterion, device, 
                    mean=mean_tensor, std=std_tensor, masks=masks
                )
                bootstrap_mean, ci_lower, ci_upper = bootstrap_testset(preds, labels, iterations=200, seed=42)
                
                loss_dict[name] = loss
                loss_dict[name + "_mse_bootstrapped"] = bootstrap_mean
                loss_dict[name + "_ci_lower"] = ci_lower
                loss_dict[name + "_ci_upper"] = ci_upper
            
            # Accumulate results for averaging
            for key, value in loss_dict.items():
                if key not in avg_loss_dict:
                    avg_loss_dict[key] = []
                avg_loss_dict[key].append(value)

        for key in avg_loss_dict:
            avg_loss_dict[key] = np.mean(avg_loss_dict[key])
        
        # Add to results
        df = pd.DataFrame(avg_loss_dict, index=[f"{num_failures}_sensors_failed"])
        results_df = pd.concat([results_df, df], axis=0)
    
    return results_df

def run_test_multiple_masks(model, dataloader, criterion, device, mean=None, std=None, masks=None):
    """
    Run test with multiple simultaneous sensor masks applied.
    
    Args:
        masks: List of tuples (mask_object, feature_to_mask)
    """
    labels = []
    preds = []
    
    model.eval()
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            
            if mean is not None and std is not None:
                # Apply all masks
                if masks is not None:
                    for mask, feature_to_mask in masks:
                        x = mask.apply_mask(x, feature_to_mask)
                
                # Normalize
                X = torch.clone(x)
                X[:,:,:] = torch.Tensor((x[:,:,:].cpu() - mean) / std).to(device)
            else:
                X = x
            
            pred = model(X)[:,-1]
            preds += np.array(pred.cpu()).tolist()
            labels += np.array(y.cpu()).tolist()
    
    loss = criterion(torch.tensor(preds), torch.tensor(labels)).item()
    return preds, labels, loss