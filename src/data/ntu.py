import hydra
import numpy as np
from lightning import LightningDataModule
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from src.data.tools import *


class NTU60Dataset(Dataset):
    """
    A dataset class for the NTU RGB+D 60 dataset.

    Args:
        name (str): The name of the dataset.
        dataset (object): An object containing dataset configurations.

    Attributes:
        name (str): The name of the dataset.
        data_path (str): The path to the dataset file.
        split (str): The dataset split, either 'train' or 'test'.
        window_size (int): The size of the window for data processing.
        use_mmap (bool): Whether to use memory-mapped file for loading data.
        p_interval (float): The interval for data preprocessing.
        random_rot (bool): Whether to apply random rotation during preprocessing.
        speed_up_down (bool): Whether to apply speed up/down augmentation.
        data (list): The list of processed data sequences.
        labels (list): The list of labels corresponding to the data sequences.

    Methods:
        load_data():
            Loads and processes the dataset from the specified file path.
        
        __len__():
            Returns the number of data sequences in the dataset.
        
        __getitem__(index):
            Retrieves the data sequence and its corresponding adjacency matrix and label at the specified index.
    """
    def __init__(self, name, dataset):
        self.name = name
        self.data_path = dataset.data_path
        self.split = dataset.split
        self.window_size = dataset.window_size
        self.use_mmap = dataset.use_mmap
        self.p_interval = dataset.p_interval
        self.random_rot = dataset.random_rot
        self.speed_up_down = dataset.speed_up_down
        self.load_data()

    def load_data(self):
        """
        Load and preprocess data from a .npz file.

        This method loads data from the specified file path, processes it based on the split type 
        (train, test, or both), reshapes and transposes the data, and filters out frames with no 
        valid data. The processed data is stored in the `self.data` attribute.

        Attributes:
            self.data_path (str): Path to the .npz file containing the data.
            self.use_mmap (bool): Whether to use memory-mapped mode for loading the data.
            self.split (str): The type of data split to load ('train', 'test', or other).
            self.data (list): List to store the processed data.
            self.labels (list): List to store the labels (currently not used).

        Raises:
            FileNotFoundError: If the specified file path does not exist.

        Logs:
            Logs the size of the loaded data for the specified split.
        """
        npz_data = np.load(self.data_path, mmap_mode='r') if self.use_mmap else np.load(self.data_path)
        if self.split == "train":
            data = npz_data["x_train"]
        elif self.split == "test":
            data = npz_data["x_test"]
        else:
            data = np.concatenate([npz_data["x_train"], npz_data["x_test"]], axis=0)
        N, T, _ = data.shape
        data = data.reshape((N, T, 2, 25, 3)).transpose(0, 4, 3, 1, 2)
        data = np.concatenate([data[:, :, :, :, 0], data[:, :, :, :, 1]], axis=0)
        self.data = []
        self.labels = []
        for index in tqdm(range(0, len(data)), total=len(data)):
            x = data[index]
            nonzero_indices = np.where(np.any(x != 0, axis=(0, 1)))[0]
            valid_frame_num = nonzero_indices[-1] + 1 if nonzero_indices.size > 0 else 0
            if valid_frame_num > 0:
                self.data += [x]
        hydra.utils.log.info(f"{self.split} data size: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        """
        Retrieve the data and adjacency matrix for a given index.

        Args:
            index (int): The index of the data to retrieve.

        Returns:
            dict: A dictionary containing:
                - "data" (Tensor): The preprocessed sequence data.
                - "adj" (Tensor): The adjacency matrix for the graph.
                - "labels" (Tensor): The label tensor, initialized to 0.
        """
        sequence = preprocessing(self.data[index], self.p_interval, self.window_size, self.random_rot, self.speed_up_down)
        adj = create_graph_adjacency(n_nodes=25)
        return {"data": sequence, "adj": adj, "labels": torch.tensor(0).long()}


class DatasetPretrainModule(LightningDataModule):
    """
    A PyTorch Lightning DataModule for pretraining datasets.

    Args:
        data (Namespace): A namespace containing dataset and dataloader parameters.

    Attributes:
        params (Namespace): Dataloader parameters.
        name (str): Name of the dataset.
        train_dataset (NTU60Dataset): Training dataset instance.

    Methods:
        train_dataloader():
            Returns a DataLoader for the training dataset.
    """
    def __init__(self, data):
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net"])
        self.params = data.dataloader
        self.name = data.dataset.name
        self.train_dataset = NTU60Dataset(data.dataset.name, data.dataset.train)

    def train_dataloader(self):
        """
        Creates and returns a DataLoader for the training dataset.

        Returns:
            DataLoader: A DataLoader instance configured with the training dataset,
                        batch size, number of workers, pin memory setting, and shuffle enabled.
        """
        return DataLoader(
            dataset=self.train_dataset,
            batch_size=self.params.train.batch_size,
            num_workers=self.params.train.num_workers,
            pin_memory=self.params.train.pin_memory,
            shuffle=True
        )
