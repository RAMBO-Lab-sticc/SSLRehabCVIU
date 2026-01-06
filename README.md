# SSL-Rehab: Assessment of Physical Rehabilitation Exercises Through Self-Supervised Learning of 3D Skeleton Representations

## Abstract
Rehabilitation aims to assist individuals in recovering or enhancing functions that have been lost or impaired due to injury, illness, or disease. The automatic assessment of physical rehabilitation exercises offers a valuable method for patient supervision, complementing or potentially substituting traditional clinical evaluations. However, acquiring large-scale annotated datasets presents challenges, prompting the need for self-supervised learning and transfer learning in the rehabilitation domain. Our proposed approach integrates these two strategies through Low-Rank Adaptation (LoRA) for both pretraining and fine-tuning. Specifically, we train a foundation model to learn robust 3D skeleton features that adapt to varying levels of masked motion complexity through a three-stage process. In the first stage, we apply a high masking ratio to a subset of joints, using a transformer-based architecture with a graph embedding layer to capture fundamental motion features. In the second stage, we reduce the masking ratio and expand the model’s capacity to learn more intricate motion patterns and interactions between joints. Finally, in the third stage, we further lower the masking ratio to enable the model to refine its understanding of detailed motion dynamics, optimizing its overall performance. During the second and third stages, LoRA layers are incorporated to extract unique features tailored to each masking level, ensuring efficient adaptation without significantly increasing the model size. Fine-tuning for downstream tasks shows that the model performs better when different masked motion levels are utilized. Through extensive experiments conducted on the publicly available KIMORE and UI-PRMD datasets, we demonstrate the effectiveness of our approach in accurately evaluating the execution quality of rehabilitation exercises, surpassing state-of-the-art performance across all metrics.

[Paper link](https://www.sciencedirect.com/science/article/abs/pii/S1077314224003564)
Authors: [Ikram Kourbane](https://www.linkedin.com/in/ikram-kourbane/)*, [Panagiotis Papadakis](url) and [Mihai Andries](url)

## Article citation
The provided code is based on the method described in the following article :

```latex
@article{KOURBANE2025104275,
title = {SSL-Rehab: Assessment of physical rehabilitation exercises through self-supervised learning of 3D skeleton representations},
journal = {Computer Vision and Image Understanding},
volume = {251},
pages = {104275},
year = {2025},
issn = {1077-3142},
doi = {https://doi.org/10.1016/j.cviu.2024.104275},
url = {https://www.sciencedirect.com/science/article/pii/S1077314224003564},
author = {Ikram Kourbane and Panagiotis Papadakis and Mihai Andries},
}
  ```

## Cloning the Repository

To clone the repository, use the following command:

```sh
git clone https://gitlab.imt-atlantique.fr/i22kourb/SSLRehabCVIU
```

This will create a local copy of the repository on your machine. Navigate to the project directory after cloning:

```sh
cd SSLRehabCVIU
```

## Instructions

### Installing Anaconda

To install Anaconda, follow these steps:

1. **Download the Anaconda Installer:**
  - Go to the [Anaconda Distribution](https://www.anaconda.com/products/distribution) page.
  - Download the installer for your operating system (Windows, macOS, or Linux).

2. **Run the Installer:**
    - Open a terminal and navigate to the directory where the installer was downloaded.
    - Run the following command (replace `Anaconda3-2023.07-Linux-x86_64.sh` with the name of the downloaded file):
     ```sh
     bash Anaconda3-2023.07-Linux-x86_64.sh
     ```
    - Follow the prompts to complete the installation.

3. **Verify the Installation:**
  - Open a new terminal or command prompt.
  - Run the following command to verify that Anaconda is installed correctly:
    ```sh
    conda --version
    ```

You should see the version of Anaconda displayed, indicating that the installation was successful.

### Creating an Environment from the YAML File
To create a conda environment from the provided YAML file, follow these steps:

1. Open a terminal.
2. Navigate to the directory containing the `environment.yaml` file.
3. Change the path to your prefered location (`prefix` value in `environment.yaml`).
4. Run the following command:
    ```sh
    conda env create -f environment.yaml
    ```
5. Activate the environment:
    ```sh
    conda activate SSLRehab
    ```

## Folder Structure

The following is the folder structure of the project:

```
SSLRehabCVIU/
├── data/
│   ├── kimore_deb/
│   ├── ntu/
│   └── preprocessing/
├── src/
│   ├── data/
│   │   ├── kimore.py
│   │   ├── ntu.py
│   │   └── tools.py
│   ├── models/
│   │   ├── functions.py
│   │   └── layers.py
│   │   └── model_finetune.py
│   │   └── model_pretrain.py
│   │   └── transformer_finetune_kimore.py
│   │   └── transformer_pretrain.py
│   └── finetune_kimore.py
│   └── pretrain_ntu.py
│   └── utils.py
├── environment.yaml
├── config_finetune_kimore.yaml
├── config_pretrain_ntu.yaml
├── train_and_finetune.sh
├── environment.yaml
└── README.md
```

### Datasets

#### Pretraining Dataset: NTU-60
The NTU-60 dataset is used for pretraining the model. It contains 3D skeleton data for various human actions, which helps in learning robust 3D skeleton features.

#### Finetuning Dataset: KIMORE
The KIMORE dataset is used for finetuning the model. It includes data specifically related to rehabilitation exercises, allowing the model to adapt and perform well in assessing the quality of these exercises.

#### data/
- **kimore_deb/**: Contains data specific to the Kimore dataset.
- **ntu/**: Contains data specific to the NTU dataset.

We provide links to download the preprocessed datasets for NTU and KIMORE. Use the following links to download the datasets:

- [Download NTU Preprocessed Dataset](https://partage.imt.fr/index.php/s/YRNT3kKrgbLXAJ4)
- [Download KIMORE Preprocessed Dataset](https://partage.imt.fr/index.php/s/F4eXdPsSpatEFCA)

After downloading, extract the datasets into the `data/` directory:

```sh
tar -xvzf ntu.tar.gz
tar -xvzf kimore_deb.tar.gz
```

#### src/
- **data/**: Contains scripts for handling datasets.
  - `kimore.py`: Script for handling the Kimore dataset.
  - `ntu.py`: Script for handling the NTU dataset.
  - `tools.py`: Contains utility functions for data processing.
- **models/**: Contains scripts related to model definitions and functions.
  - `functions.py`: Contains functions used by the models.
  - `layers.py`: Defines custom layers used in the models.
  - `model_finetune.py`: Script for fine-tuning the model.
  - `model_pretrain.py`: Script for pretraining the model.
  - `transformer_finetune_kimore.py`: Script for fine-tuning a transformer model on the Kimore dataset.
  - `transformer_pretrain.py`: Script for pretraining a transformer model.
  - `finetune_kimore.py`: Script for fine-tuning on the Kimore dataset.
  - `pretrain_ntu.py`: Script for pretraining on the NTU dataset.
  - `utils.py`: Contains utility functions used across the project.

### Configuration Files
- `environment.yaml`: Configuration file for setting up the project's environment, including dependencies.
- `config_finetune_kimore.yaml`: Configuration file for fine-tuning on the Kimore dataset.
- `config_pretrain_ntu.yaml`: Configuration file for pretraining on the NTU dataset.

We have added comments in the pretraining and finetuning configuration files as well as in the Python scripts to improve readability and understanding of the code. These comments provide explanations for the parameters and functions used, making it easier to follow the workflow and modify the code if necessary.

Example: when you start fine-tuning for stage 0, you should carefully specify the stage name and the checkpoint of the stage 0 pretrained weights path.

If you encounter any absolute paths in the code or configuration files that point to the `i22kourb` account, make sure to replace them with the path to your own account. This ensures that the scripts and configurations will work correctly in your environment.

Example:
If you find a path like `/home/i22kourb/code/SSLRehabCVIU/`, change it to `/home/<your_account>/code/SSLRehabCVIU/`.

Replace `<your_account>` with your actual account name.

### Running the Training and Finetuning Script

#### Setting Up Weights & Biases

Before running the training and finetuning script, ensure you have a Weights & Biases (W&B) account. Follow these steps to configure W&B:

1. Create an account on [Weights & Biases](https://wandb.ai/site).
2. Obtain your API key from your W&B account settings.
3. Configure W&B with your API key (it should be in [Weights & Biases Authorization](https://wandb.ai/authorize)) by running the following command in your terminal:
  ```sh
  wandb login
  ```
4. Enter your API key when prompted.

Once W&B is configured, you can proceed with running the training and finetuning script.

#### Downloading the checkpoints
Important note: this section is just if you want to evaluate directly. Running the next commands (training) it will overwrite the logs.

We provide log files that contain the checkpoints of the pretrained and finetuned models. 
You can find the logs zipped file in [Partage](https://partage.imt.fr/index.php/s/qtDwrijkNotbTiy).
To extract it use the following command:

```sh
tar -xvzf logs.tar.gz
```

#### Running the pretrain and finetune script
To run the training and finetuning process, use the provided shell script. Follow these steps:

1. Open a terminal.
2. Navigate to the project directory.
3. Execute the script by running:
  ```sh
  bash train_and_finetune.sh
  ```

This script will initiate the training and finetuning processes as configured in the respective YAML files.


## Results
The results of our experiments are shown in Weights & Biases (W&B).

### Pretraining
- [Pretraining Stage 0](https://wandb.ai/ikram-kourbane-imt-atlantique/pretrain_ntu/runs/gqw2ait3?nw=nwuserikramkourbane)
- [Pretraining Stage 1](https://wandb.ai/ikram-kourbane-imt-atlantique/pretrainV2_ntu/runs/nekhsrf0?nw=nwuserikramkourbane)
- [Pretraining Stage 2](https://wandb.ai/ikram-kourbane-imt-atlantique/pretrainV2_ntu/runs/7y75b5uz?nw=nwuserikramkourbane)

### Finetuning
- [Finetuning Stage 0](https://wandb.ai/ikram-kourbane-imt-atlantique/finetuneV2_kimore/runs/uw4i3joo?nw=nwuserikramkourbane)
- [Finetuning Stage 1](https://wandb.ai/ikram-kourbane-imt-atlantique/finetuneV2_kimore/runs/rj9j5ymg?nw=nwuserikramkourbane)
- [Finetuning Stage 2](https://wandb.ai/ikram-kourbane-imt-atlantique/finetuneV2_kimore/runs/yszvwp4h?nw=nwuserikramkourbane)

#### Evaluating the model on KIMORE

To evaluate the model, use the script `src/evaluate_kimore.py` along with the configuration file `config_evaluate_kimore.yaml`. This script will load the pretrained model and run evaluations on the Kimore dataset to assess its performance. Ensure that the paths in the configuration file are correctly set to point to your data and model checkpoints. Execute the evaluation script by running the following command in your terminal:

```sh
python src/evaluate_kimore.py
```

## Demo Script

The demo script provided in this repository is based on Gradio and is designed to evaluate rehabilitation exercises. Follow the steps below to use the demo script:

1. **Run the Demo Script:**

  To launch the demo script, execute the following command:

  ```sh
  python src/demo.py
  ```

  This will start a Gradio interface in your browser, allowing you to interact with the demo.

2. **Capture Kinect Frames:**

  We have another repository [here](https://gitlab.imt-atlantique.fr/i22kourb/kinectv2python) to capture data using Kinect. Specifically, we use the script: [lecture_3_save.py](https://gitlab.imt-atlantique.fr/i22kourb/kinectv2python/-/blob/main/lecture_3_save.py) to capture and save the data.

3. **Copy the Absolute Path to the NPY Files:**

  In the Gradio interface, you will need to provide the absolute path to the NPY files containing the 3D skeleton data. Copy the path to your NPY files and paste it into the appropriate field in the Gradio interface.
