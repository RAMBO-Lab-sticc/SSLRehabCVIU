import os
import hydra
import numpy as np
from torch.utils.data import Dataset, DataLoader
from src.data.tools import *
from lightning import LightningDataModule


def normalize_scores(scores, min_score, max_score):
    """
    Normalize the given scores to a range between 0 and 1.

    Parameters:
    scores (array-like): The scores to be normalized.
    min_score (float): The minimum score in the original range.
    max_score (float): The maximum score in the original range.

    Returns:
    array-like: The normalized scores.
    """
    return (scores - min_score) / (max_score - min_score)


class KimoreDataset(Dataset):
    """
    A custom dataset class for the Kimore dataset.
    Args:
        name (str): The name of the dataset.
        dataset (object): An object containing dataset configurations such as data_path, split, window_size, use_mmap, p_interval, random_rot, and speed_up_down.
    Attributes:
        name (str): The name of the dataset.
        data_path (str): Path to the dataset.
        split (str): The dataset split (e.g., 'train', 'val', 'test').
        window_size (int): The size of the window for data preprocessing.
        use_mmap (bool): Whether to use memory mapping.
        p_interval (tuple): The interval for preprocessing.
        random_rot (bool): Whether to apply random rotation during preprocessing.
        speed_up_down (list): List of speed up/down factors for data augmentation.
        data (np.ndarray): The concatenated data from all exercises.
        labels (np.ndarray): The concatenated labels from all exercises.
        scores (np.ndarray): The concatenated scores from all exercises.
    Methods:
        __len__(): Returns the length of the dataset.
        __getitem__(index): Returns a dictionary containing the data, adjacency matrix, score, and labels for the given index.
    """
    def __init__(self, name, dataset):
        self.name = name
        self.data_path = dataset.data_path
        self.split = dataset.split
        self.window_size = dataset.window_size
        self.use_mmap = dataset.use_mmap
        self.p_interval = dataset.p_interval
        self.random_rot = dataset.random_rot
        self.speed_up_down = list(dataset.speed_up_down)
        
        data = []
        labels = []
        scores = []
        for ex in range(1, 6):
            d = np.load(os.path.join(self.data_path, f'exercise{ex}.npz'))
            x = d[f'X_{dataset.split}']
            y = d[f'y_{dataset.split}']
            s = d[f'scores_{dataset.split}']
            data += [x]
            labels += [y]
            scores += [s]
        self.data = np.concatenate(data, axis=0)
        self.labels = np.concatenate(labels, axis=0)
        self.scores = np.concatenate(scores, axis=0)
        hydra.utils.log.info(f"{self.split} data size: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        """
        Retrieve a single data sample from the dataset.

        Args:
            index (int): Index of the data sample to retrieve.

        Returns:
            dict: A dictionary containing the following keys:
                - 'data' (Tensor): The preprocessed data sequence.
                - 'adj' (Tensor): The adjacency matrix for the graph.
                - 'score' (Tensor): The normalized score as a float tensor.
                - 'labels' (Tensor): The label as a long tensor.
        """
        label = self.labels[index]
        score = self.scores[index][0]
        score = normalize_scores(score, min_score=10.0, max_score=50.0)
        sequence = preprocessing(self.data[index], self.p_interval, self.window_size, self.random_rot, self.speed_up_down)
        adj = create_graph_adjacency(n_nodes=25)
        return {'data': sequence, 'adj': adj, 'score': torch.tensor(score).float(), 'labels': torch.tensor(label).long()}


class DatasetFinetuneModuleKimore(LightningDataModule):
    """
    DatasetFinetuneModuleKimore is a LightningDataModule for handling the Kimore dataset.
    Attributes:
        params (Namespace): Parameters for the dataloader.
        classes (list): List of classes in the dataset.
        train_dataset (KimoreDataset): Training dataset.
        val_dataset (KimoreDataset): Validation dataset.
    Methods:
        __init__(data):
            Initializes the DatasetFinetuneModuleKimore with the given data.
        train_dataloader():
            Returns the DataLoader for the training dataset.
        val_dataloader():
            Returns the DataLoader for the validation dataset.
        test_dataloader():
            Returns the DataLoader for the test dataset (same as validation dataset).
    """
    def __init__(self, data):
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net"])
        self.params = data.dataloader
        self.classes = data.dataloader.classes
        self.train_dataset = KimoreDataset(data.dataset.name, data.dataset.train)
        self.val_dataset = KimoreDataset(data.dataset.name, data.dataset.validation)

    def train_dataloader(self):
        """
        Returns a DataLoader for the training dataset.

        This DataLoader is configured with the training dataset, batch size, 
        number of workers, pin memory setting, and shuffling enabled.

        Returns:
            DataLoader: A DataLoader instance for the training dataset.
        """
        return DataLoader(
            dataset=self.train_dataset,
            batch_size=self.params.train.batch_size,
            num_workers=self.params.train.num_workers,
            pin_memory=self.params.train.pin_memory,
            shuffle=True
        )

    def val_dataloader(self):
        """
        Creates and returns a DataLoader for the validation dataset.

        Returns:
            DataLoader: A DataLoader instance for the validation dataset with the specified
                        batch size, number of workers, pin memory setting, and shuffling disabled.
        """
        return DataLoader(
            dataset=self.val_dataset,
            batch_size=self.params.validation.batch_size,
            num_workers=self.params.validation.num_workers,
            pin_memory=self.params.validation.pin_memory,
            shuffle=False
        )
        
    def test_dataloader(self):
            """
            Returns a DataLoader for the validation dataset.

            This DataLoader is used to load the validation dataset in batches for testing purposes.
            It uses the parameters specified in the `self.params.validation` configuration.

            Returns:
                DataLoader: A DataLoader instance for the validation dataset.
            """
            return DataLoader(
            dataset=self.val_dataset,
            batch_size=self.params.validation.batch_size,
            num_workers=self.params.validation.num_workers,
            pin_memory=self.params.validation.pin_memory,
            shuffle=False
        )
