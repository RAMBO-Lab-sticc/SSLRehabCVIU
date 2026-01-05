import hydra
import pyrootutils
from torch.utils.data import DataLoader
import torch
from tqdm import tqdm
import torch.nn.functional as F

pyrootutils.setup_root(__file__, indicator="environment.yml", pythonpath=True)

from src.models.transformer_finetune_kimore import TransformerFinetune
from src.utils import get_pylogger, print_config_tree
from src.data.kimore import KimoreDataset

pylogger_instance = get_pylogger(__name__)


def calculate_scores(outputs, targets):
    """
    Calculate evaluation scores between predicted and target values.

    Args:
        outputs (list of torch.Tensor): List of tensors containing the predicted values.
        targets (list of torch.Tensor): List of tensors containing the ground truth values.

    Returns:
        dict: A dictionary containing the following evaluation metrics:
            - 'MAD': Mean Absolute Deviation
            - 'MAPE': Mean Absolute Percentage Error
            - 'RMSE': Root Mean Squared Error
    """
    scores_gt, scores_pred = torch.cat(outputs, dim=0), torch.cat(targets, dim=0)
    mad = torch.mean(abs(scores_gt-scores_pred))
    mape = torch.mean(torch.abs((scores_gt-scores_pred)/(scores_gt+10e-8))) * 100
    rmse = torch.sqrt(F.mse_loss(scores_gt, scores_pred))
    return {'MAD': mad, 'MAPE': mape, 'RMSE': rmse}


@hydra.main(version_base="1.3", config_path="../", config_name="config_evaluate_kimore.yaml")
def main(cfg):
    print_config_tree(cfg, resolve=True, save_to_file=False)
    dataloader = DataLoader(
        dataset=KimoreDataset(cfg.data.dataset.name, cfg.data.dataset.test),
        batch_size=cfg.data.dataloader.test.batch_size,
        num_workers=cfg.data.dataloader.test.num_workers,
        pin_memory=cfg.data.dataloader.test.pin_memory,
        shuffle=False
    )
    net = TransformerFinetune(lora_stage=cfg.model.lora_stage, lora_rank=cfg.model.lora_rank)
    state_dict = torch.load(cfg.ckpt_path)['state_dict']
    for key in list(state_dict.keys()):
        state_dict[key.replace('net.', '')] = state_dict.pop(key)
    net.load_state_dict(state_dict, strict=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(device)
    net.eval()

    outputs_test = []
    targets_test = []
    classes_test = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            batch['data'], batch['adj'] = batch['data'].to(device), batch['adj'].to(device)
            batch['labels'] = batch['labels'].to(device)
            batch['score'] = batch['score'].to(device)
            outputs = net(batch['data'], batch['adj'][0]).squeeze(1)
            outputs_test += [outputs]
            targets_test += [batch['score']]
            classes_test += [batch['labels']]
    
    scores = calculate_scores(outputs_test, targets_test)
    
    hydra.utils.log.info(f"test MAD: {scores['MAD']}")
    hydra.utils.log.info(f"test MAPE: {scores['MAPE']}")
    hydra.utils.log.info(f"test RMSE: {scores['RMSE']}")
    
        
if __name__ == "__main__":
    main()