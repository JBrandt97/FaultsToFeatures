
import torch

"""
This script provides classes for simulating sensor failures
on PyTorch tensors. These tensors are typically expected to represent
time series data with dimensions (batch_size, sequence_length, num_features).

Each class simulates a specific failure mode, as described in the paper.

Classes:
    bias_mask_T: Applies a constant additive bias to a specified feature.
    mean_mask_T: Replaces the values of a specified feature with a constant mean value (hard fault).
    performance_degradation_mask_T: Adds random noise to a specified feature,
                                   simulating performance degradation. The noise
                                   is scaled by the feature's standard deviation
                                   and a given noise level.
    scaling_mask_T: Multiplies the values of a specified feature by a constant
                    scaling factor.
    linear_drift_mask_T: Applies a linear time-varying offset to a specified feature.
    nonlinear_drift_mask_T: Applies a non-linear (quadratic) time-varying offset to a specified feature.
    outliers_mask_T: Introduces occasional random deviations at random time points.
    trimming_constant_mask_T: Restricts values to a range, setting constant value outside bounds.
    trimming_varying_mask_T: Restricts values to a range, applying time-varying offset outside bounds.
    time_varying_scaling_mask_T: Applies time-varying multiplicative scaling to a specified feature.
"""

# Bias
class bias_mask_T():
    def __init__(self, bias):
        self.bias = bias

    def apply_mask(self, X, feature_to_mask):
        tensor = torch.clone(X)
        tensor[:,:,feature_to_mask] = self.bias + tensor[:,:,feature_to_mask]
        return tensor

# Mean
class mean_mask_T():
    def __init__(self, mean):
        self.mean = mean

    def apply_mask(self, X, feature_to_mask):
        tensor = torch.clone(X)
        tensor[:,:,feature_to_mask] = self.mean
        return tensor
    
# Noise
class performance_degradation_mask_T():
    def __init__(self, std, noise_level = 0.4):
        self.std = std
        self.noise_level = noise_level

    def apply_mask(self, X, feature_to_mask):
        tensor = torch.clone(X)
        noise = torch.normal(mean=0, std=self.std * self.noise_level, size=(tensor.size(0), tensor.size(1), tensor.size(2))).to(X.device)
        tensor[:,:,feature_to_mask] = noise[:,:,feature_to_mask] + tensor[:,:,feature_to_mask]
        return tensor
    
# Scaling
class scaling_mask_T():
    def __init__(self, mult):
        self.mult = mult

    def apply_mask(self, X, feature_to_mask):
        tensor = torch.clone(X)
        tensor[:,:,feature_to_mask] = tensor[:,:,feature_to_mask] * self.mult
        return tensor

# Time-varying scaling
class time_varying_scaling_mask_T():
    def __init__(self, scaling_coeff_linear, base_scaling=1.0):
        """
        Args:
            scaling_coeff_linear: Linear coefficient for time-varying scaling
            base_scaling: Base scaling factor (default: 1.0)
        """
        self.scaling_coeff_linear = scaling_coeff_linear
        self.base_scaling = base_scaling

    def apply_mask(self, X, feature_to_mask):
        tensor = torch.clone(X)
        batch_size, seq_len, num_features = tensor.shape
        
        # Create time-varying scaling factor α(t) = base_scaling + scaling_coeff_linear * t
        time_steps = torch.arange(seq_len, dtype=torch.float32).to(X.device)
        
        # Use fixed coefficients for all batch elements
        scaling_factor = self.base_scaling + self.scaling_coeff_linear * time_steps
        
        # Apply the same scaling factor to all batch elements
        tensor[:, :, feature_to_mask] = tensor[:, :, feature_to_mask] * scaling_factor.unsqueeze(0)
        
        return tensor

# Drift - Linear time-varying offset
class linear_drift_mask_T():
    def __init__(self, drift_rate):
        """
        Args:
            drift_rate: Rate of linear drift per time step
        """
        self.drift_rate = drift_rate

    def apply_mask(self, X, feature_to_mask):
        tensor = torch.clone(X)
        batch_size, seq_len, num_features = tensor.shape
        time_steps = torch.arange(seq_len, dtype=torch.float32).to(X.device)
        drift = self.drift_rate * time_steps  # shape: (seq_len,)
        tensor[:, :, feature_to_mask] = tensor[:, :, feature_to_mask] + drift.unsqueeze(0)
        return tensor

# Drift - Non-linear time-varying offset (quadratic)
class nonlinear_drift_mask_T():
    def __init__(self, drift_coeff_linear, drift_coeff_quadratic):
        """
        Args:
            drift_coeff_linear: Linear coefficient for drift
            drift_coeff_quadratic: Quadratic coefficient for drift
        """
        self.drift_coeff_linear = drift_coeff_linear
        self.drift_coeff_quadratic = drift_coeff_quadratic

    def apply_mask(self, X, feature_to_mask):
        tensor = torch.clone(X)
        batch_size, seq_len, num_features = tensor.shape
        time_steps = torch.arange(seq_len, dtype=torch.float32).to(X.device)
        drift = self.drift_coeff_linear * time_steps + self.drift_coeff_quadratic * time_steps**2  # shape: (seq_len,)
        tensor[:, :, feature_to_mask] = tensor[:, :, feature_to_mask] + drift.unsqueeze(0)
        return tensor

# Outliers - Occasional random deviations
class outliers_mask_T():
    def __init__(self, outlier_probability, deviation_range):
        """
        Args:
            outlier_probability: Probability of outlier at each time step
            deviation_range: Tuple (l, u) for uniform distribution bounds
        """
        self.outlier_probability = outlier_probability
        self.deviation_range = deviation_range

    def apply_mask(self, X, feature_to_mask):
        tensor = torch.clone(X)
        batch_size, seq_len, num_features = tensor.shape
        
        # Generate outlier indicators (gamma(t))
        outlier_indicators = torch.rand(batch_size, seq_len).to(X.device) < self.outlier_probability
        
        # Generate random deviations from uniform distribution
        l, u = self.deviation_range
        deviations = torch.rand(batch_size, seq_len).to(X.device) * (u - l) + l
        
        # Apply outliers only where indicators are True
        outlier_mask = outlier_indicators.float()
        tensor[:,:,feature_to_mask] = tensor[:,:,feature_to_mask] + outlier_mask * deviations
        
        return tensor

# Trimming - Varying value outside bounds (with dampening)
class trimming_varying_mask_T():
    def __init__(self, bounds, damping_factor=0.8):
        """
        Args:
            bounds: Tuple (l, u) defining the valid range
            damping_factor: Factor by which signal is dampened outside bounds (0 < damping_factor < 1)
        """
        self.bounds = bounds
        self.damping_factor = damping_factor

    def apply_mask(self, X, feature_to_mask):
        tensor = torch.clone(X)
        l, u = self.bounds
        
        # Apply dampening to values outside bounds while following original trajectory
        feature_data = tensor[:, :, feature_to_mask]
        
        # For values below lower bound
        below_bound = feature_data < l
        dampened_below = l + (feature_data - l) * self.damping_factor
        
        # For values above upper bound  
        above_bound = feature_data > u
        dampened_above = u + (feature_data - u) * self.damping_factor
        
        # Apply dampening
        tensor[:, :, feature_to_mask] = torch.where(below_bound, dampened_below,
                                                   torch.where(above_bound, dampened_above, 
                                                              feature_data))
        return tensor
    
# Trimming - Constant value outside bounds
class trimming_constant_mask_T():
    def __init__(self, bounds):
        """
        Args:
            bounds: Tuple (l, u) defining the valid range
        """
        self.varying_mask = trimming_varying_mask_T(bounds, damping_factor=0.0)

    def apply_mask(self, X, feature_to_mask):
        return self.varying_mask.apply_mask(X, feature_to_mask)



