import torch
from torch.utils.data import Dataset
import warnings

class sequential_dataset(Dataset):
    def __init__(
        self,
        df,
        target,
        seq_length,
        columns_to_drop,
        dtype=torch.float32,
        pre_sequenced=False,
    ):
        self.data = df.copy(deep=True)
        self.seq_length = seq_length
        self.pre_sequenced = pre_sequenced

        if self.pre_sequenced and len(self.data) != self.seq_length:
            warnings.warn(
                f"In pre_sequenced mode, but DataFrame length ({len(self.data)}) "
                f"does not match seq_length ({self.seq_length}). "
                f"Using entire DataFrame as one sequence."
            )
            self.seq_length = len(self.data)

        self.y = torch.tensor(self.data[target].to_numpy(), dtype=dtype)
        self.X_columns = self.data.drop(columns_to_drop, axis=1).columns
        self.X = torch.tensor(
            self.data.drop(columns_to_drop, axis=1).to_numpy(),
            dtype=dtype,
        )

    def __getitem__(self, index):
        if self.pre_sequenced:
            # The entire DataFrame is one item, index will be 0
            x = self.X
            y = self.y[-1]  # Assume target is the last value
        else:
            # Original sliding window logic
            x = self.X[index : index + self.seq_length]
            y = self.y[index + self.seq_length - 1]
        return x, y

    def __len__(self):
        if self.pre_sequenced:
            # Each DataFrame is a single sample
            return 1
        else:
            # Original sliding window logic
            return len(self.data) - self.seq_length

class unsupervised_sequential_dataset(Dataset):
    def __init__(
        self,
        df,
        seq_length,
        columns_to_drop,
        dtype=torch.float32,
        pre_sequenced=False,
    ):
        self.data = df.copy(deep=True)
        self.seq_length = seq_length
        self.pre_sequenced = pre_sequenced

        if self.pre_sequenced and len(self.data) != self.seq_length:
            warnings.warn(
                f"In pre_sequenced mode, but DataFrame length ({len(self.data)}) "
                f"does not match seq_length ({self.seq_length}). "
                f"Using entire DataFrame as one sequence."
            )
            self.seq_length = len(self.data)

        self.X = torch.tensor(
            self.data.drop(columns_to_drop, axis=1).to_numpy(),
            dtype=dtype,
        )

    def __getitem__(self, index):
        if self.pre_sequenced:
            # The entire DataFrame is one item, index will be 0
            x = self.X
        else:
            # Original sliding window logic
            x = self.X[index : index + self.seq_length]
        return x

    def __len__(self):
        if self.pre_sequenced:
            # Each DataFrame is a single sample
            return 1
        else:
            # Original sliding window logic
            return len(self.data) - self.seq_length