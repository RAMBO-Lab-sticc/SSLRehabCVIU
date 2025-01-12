import hydra
import pyrootutils
from torch.utils.data import DataLoader
import torch
from tqdm import tqdm
import torch.nn.functional as F
import gradio as gr

pyrootutils.setup_root(__file__, indicator="environment.yml", pythonpath=True)

from src.data.tools import create_graph_adjacency, get_body_parts, preprocessing
from src.models.transformer_finetune_kimore import TransformerFinetune
from src.utils import get_pylogger, print_config_tree
from src.data.kimore import KimoreDataset, normalize_scores

pylogger_instance = get_pylogger(__name__)


def load_model_weights(cfg, device):
    net = TransformerFinetune(lora_stage=cfg.model.lora_stage, lora_rank=cfg.model.lora_rank)
    state_dict = torch.load(cfg.ckpt_path)['state_dict']
    for key in list(state_dict.keys()):
        state_dict[key.replace('net.', '')] = state_dict.pop(key)
    net.load_state_dict(state_dict, strict=True)
    net = net.to(device)
    net.eval()
    return net

def inference(net, input_data, device):
    with torch.no_grad():
        input_data['data'] = input_data['data'].to(device)
        input_data['adj'] = input_data['adj'].to(device)
        input_data['labels'] = input_data['labels'].to(device)
        input_data['score'] = input_data['score'].to(device)
        outputs = net(input_data['data'], input_data['adj'][0]).squeeze(1)
        score = normalize_scores(outputs[0], min_score=10.0, max_score=50.0)
    return score


def load_data():
    pass

def predict_data():
    pass

def draw_img_start():
    pass

def draw_img_end():
    pass


@hydra.main(version_base="1.3", config_path="../", config_name="config_evaluate_kimore.yaml")
def main(cfg):
    print_config_tree(cfg, resolve=True, save_to_file=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_model_weights(cfg)
    body_part, NAMES = get_body_parts()
    
    frames_data = []
    
    with gr.Blocks() as demo:
        with gr.Row():
            with gr.Column():
                dataset_drop = gr.Dropdown(
                    ['fced'],
                    multiselect=False, label="Dataset", info="Select the training dataset"
                )
                classes_drop = gr.Dropdown(
                    [],
                    multiselect=False, label="Classes", info="Select the name of the exercise"
                )
                input_file = gr.Textbox(label='Data path')
                btn_load_data = gr.Button(value="Load data")
                btn_predict = gr.Button(value="Predict")
            with gr.Column():
                gt_score = gr.Label(label='Ground truth score')
                output_score = gr.Label(label='Predicted score')
        with gr.Row():
            slider_start = gr.Slider(minimum=1, maximum=100, step=1, value=1, label="Starting frame", visible=False)
            slider_end = gr.Slider(minimum=1, maximum=100, step=1, value=1, label="Ending frame", visible=False)
        with gr.Row():
            im_start = gr.Image()
            im_end = gr.Image()
        
        btn_load_data.click(load_data, inputs=[input_file], outputs=[gt_score, im_start, im_end, slider_start, slider_end])
        btn_predict.click(predict_data, inputs=[slider_start, slider_end, classes_drop], outputs=[output_score])
        slider_start.release(draw_img_start, inputs=[slider_start, slider_end], outputs=[im_start], api_name="draw_img_start")
        slider_end.release(draw_img_end, inputs=[slider_start, slider_end], outputs=[im_end], api_name="draw_img_end")
    
    data_array = None
    data = preprocessing(
        data_array, 
        cfg.data.dataset.test.p_interval, 
        cfg.data.dataset.test.window_size, 
        cfg.data.dataset.test.random_rot, 
        cfg.data.dataset.test.speed_up_down
    )
    input_data = {
        'data': data,
        'adj': create_graph_adjacency(n_nodes=25),
    }
    
    score = inference(net, input_data, device)
    hydra.utils.log.info(f"Predicted score: {score}")
    
        
if __name__ == "__main__":
    main()