# From Faults to Features: Pretraining to Learn Robust Representations against Sensor Failures

This repository contains the code to reproduce the results presented in the paper "From Faults to Features: Pretraining to Learn Robust Representations against Sensor Failures".
Paper: https://openreview.net/forum?id=9aElHWiZ72

## Project Structure

```
FaultsToFeatures/
├── configs/                  # Configuration files that define pretraining and finetuning configurations
├── data_preprocessing/       # Contains a file for reproducible preprocessing of the REVS datasets
├── datasets_raw/             # Folder for raw CSV data files downloaded via the provided links
│   └── REVS_Program_Vehicle_Dynamics_Database/
│       ├── 2013_Montery_Motorsports_Reunion/
│       ├── 2013_Montery_Motorsports_Reunion_Test/
│       └── 2013_Targa_Sixty_Six/
│   └── BeijingPM10Quality/
│   └── BeijingPM25Quality/
├── datasets/                 # Folder for processed datasets after running the preprocessing scripts
├── experiments/              # Scripts that reproduce the presented results in the paper and appendix
├── models/                   # Folder for trained model checkpoints
├── slurm_jobs/               # Slurm job files for running experiments on a cluster
├── src/                      # Source code for pretraining and fine-tuning as well as utils for preprocessing, reproducibility, testing and visualization
├── main.py                   # Entrypoint for pretraining and finetuning models
└── README.md
```

## Data Acquisition

The experiments utilize the REVS Program Vehicle Dynamics Database and the Beijing PM2.5 and PM10 datasets.

*   **2013 Targa Sixty-Six:** Kegelman, John C. and Harbott, Lene K. and Gerdes, J. Christian. (2016). Stanford Digital Repository. Available at: [http://purl.stanford.edu/yf219gg2055](http://purl.stanford.edu/yf219gg2055)
*   **2013 Monterey Motorsports Reunion:** Kegelman, John C. and Harbott, Lene K. and Gerdes, J. Christian. (2016). Stanford Digital Repository. Available at: [http://purl.stanford.edu/tt103jr6546](http://purl.stanford.edu/tt103jr6546)
*   **Beijing PM2.5 and PM10 Quality:** Zhang, S., Guo, B., Dong, A., He, J., Xu, Z. and Chen, S.X. (2017) Cautionary Tales on Air-Quality Improvement in Beijing. Proceedings of the Royal Society A, Volume 473, No. 2205, Pages 20170457. Available at: [https://zenodo.org/records/3902671](https://zenodo.org/records/3902671), [https://zenodo.org/records/3902667](https://zenodo.org/records/3902667)

## Setup and Installation

1.  **Prerequisites:**
    *   Python 3.11.7
    *   `pip` for package management
    *   `virtualenv` (recommended)

2.  **Create Virtual Environment and Install Dependencies:**
    Navigate to the root of the repository in your terminal:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    ```

3.  **Download and Organize Data:**
    Create the following directory structure within the `datasets_raw` folder and download the respective CSV files from the links above:
    *   `datasets_raw/REVS Program Vehicle Dynamics Database/2013_Montery_Motorsports_Reunion/`: Download all CSV files *except* `20130811_02_01_01_grandsport.csv`.
    *   `datasets_raw/REVS Program Vehicle Dynamics Database/2013_Montery_Motorsports_Reunion_Test/`: Download `20130811_02_01_01_grandsport.csv`.
    *   `datasets_raw/REVS Program Vehicle Dynamics Database/2013_Targa_Sixty_Six/`: Download all CSV files.
    *   `datasets_raw/BeijingPM10Quality/`: Download `BeijingPM10Quality_TRAIN.ts` and `BeijingPM10Quality_TEST.ts`.
    *   `datasets_raw/BeijingPM25Quality/`: Download `BeijingPM25Quality_TRAIN.ts` and `BeijingPM25Quality_TEST.ts`.

4.  **Run Preprocessing:**
    Execute the preprocessing scripts once.
    `python data_preprocessing/preprocess_revs.py`
    `python data_preprocessing/preprocess_beijing_pm10.py`
    `python data_preprocessing/preprocess_beijing_pm25.py`

5.  **Configure Device:**
    *   Ensure the correct computation device (e.g., `cuda`, `mps`, `cpu`) is set in the configuration files located in the `configs/` directory.
    *   Verify the device settings in the experiment files located in the `experiments/` folder.

## Reproducing Results with Slurm

*Note: Adjust the virtual environment activation command in the Slurm job files (`.job` files) to fit your cluster setup. Move the job files from `slurm_jobs/` to the root directory before execution. Alternatively, all scripts can be executed manually.*

1.  **Pretrain and Finetune Models:**
    Submit the Slurm jobs to pretrain and finetune the models.
    *   `sbatch reproduce_bm.job` - Trains benchmark model with 10 seeds.
    *   `sbatch reproduce_m_b_n.job` - Trains our approach with 10 seeds.
    *   `sbatch reproduce_m.job` - Trains traditional masking with 10 seeds.
    *   `sbatch reproduce_bias_scaling.job` - Pretrains our approach with different bias bounds.
    *   `sbatch reproduce_dmodel_scaling.job` - Pretrains our approach with different model sizes.
    *   `sbatch reproduce_noise_scaling.job` - Pretrains our model with different noise masking strength.
    *   `sbatch reproduce_other_masks.job` - Pretrains and finetunes other combination of sensor failure masks.
    *   `sbatch reproduce_beijing_pm10.job` - Pretrains and finetunes on Beijing PM10 dataset.
    *   `sbatch reproduce_beijing_pm25.job` - Pretrains and finetunes on Beijing PM2.5 dataset.

2.  **Run Experiments:**
    Execute the main experiments Slurm job to reproduce all paper results (excluding closed-loop evaluations):
    `sbatch run_experiments.job`
    *Note: In the experiment scripts found in the `experiments/` folder, there is a boolean variable `EVAL_NEW` which defaults to `False`. Set this to `True` if you wish to re-run the evaluation steps.*

3. **Additional Remarks:**
   We cannot release the code for the SimMTM comparison, as the original paper’s NC-ND license and missing repository license impose restrictions. For our experiments, we adapted the model’s head to support the state estimation task, replacing the classification head with a regression head and using MSE loss during fine-tuning. For more details see Appendix K.
## Running Training Scripts Manually

Navigate to the root of the repository for all manual training commands. The main entry point is `main.py`.

1.  **Pretraining:**
    *   Ensure a corresponding pretraining configuration file exists in `configs/` (e.g., `configs/YOUR_PT_CONFIG.yaml`).
    *   Run:
        ```bash
        python main.py --config_name configs/YOUR_PT_CONFIG.yaml --mode pretrain
        ```

2.  **Finetuning:**
    *   Ensure corresponding fine-tuning and pretraining configuration files exist in `configs/`.
    *   Run:
        ```bash
        python main.py --config_name configs/YOUR_FT_CONFIG.yaml --mode finetune
        ```

3.  **Baseline (Supervised Training without Pretraining):**
    *   Ensure a pre-training config (to define encoder architecture) and a fine-tuning config exist.
    *   In the fine-tuning config, set `pretrained_model_path` to `null`.
    *   Run:
        ```bash
        python main.py --config_name configs/YOUR_BM_CONFIG.yaml --mode finetune
        ```
