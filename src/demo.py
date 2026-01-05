import os
import cv2
import hydra
import numpy as np
import pyrootutils
import torch
import gradio as gr

pyrootutils.setup_root(__file__, indicator="environment.yml", pythonpath=True)

from src.data.tools import create_graph_adjacency, draw_body_cv2, get_body_parts, inference_preprocessing
from src.models.transformer_finetune_kimore import TransformerFinetune
from src.utils import get_pylogger, print_config_tree

pylogger_instance = get_pylogger(__name__)

# List to store image frame data
frames_data = []

# Neural network model instance (will be loaded from checkpoint)
net = None

# Application configuration settings and parameters
config = None

# Computation device (CPU/GPU) for model inference
device = None

# List of skeletal joint names for pose estimation
joints_names = None


def load_model_weights(cfg, device):
    """
    Loads the model weights from a checkpoint file and prepares the model for evaluation.

    Args:
        cfg (object): Configuration object containing model and checkpoint details.
            - cfg.model.lora_stage (int): The stage of the LoRA (Low-Rank Adaptation) model.
            - cfg.model.lora_rank (int): The rank of the LoRA model.
            - cfg.ckpt_path (str): Path to the checkpoint file containing the model weights.
        device (torch.device): The device on which to load the model (e.g., 'cpu' or 'cuda').

    Returns:
        net (TransformerFinetune): The model loaded with weights and set to evaluation mode.
    """
    net = TransformerFinetune(lora_stage=cfg.model.lora_stage, lora_rank=cfg.model.lora_rank)
    state_dict = torch.load(cfg.ckpt_path)['state_dict']
    for key in list(state_dict.keys()):
        state_dict[key.replace('net.', '')] = state_dict.pop(key)
    net.load_state_dict(state_dict, strict=True)
    net = net.to(device)
    net.eval()
    return net


def load_data(path_data, progress=gr.Progress()):
    """
    Load data from .npy files in the specified directory and process it.
    Args:
        path_data (str): The directory path where .npy files are located.
        progress (gr.Progress, optional): An instance of gr.Progress to display progress. Defaults to gr.Progress().
    Returns:
        tuple: A tuple containing:
            - img_start (numpy.ndarray): The first image with body joints drawn.
            - img_end (numpy.ndarray): The last image with body joints drawn.
            - gr.update: Update object for the start image slider.
            - gr.update: Update object for the end image slider.
    """
    global frames_data
    frames_data = []
    files = sorted([file for file in os.listdir(path_data) if '.npy' in file])
    for file in progress.tqdm(files, desc="Loading images and 3D data of Kinect"):
        try:
            data = np.load(os.path.join(path_data, file), allow_pickle=True)
            color_width = data.item().get('color_width')
            color_height = data.item().get('color_height')
            img_color = data.item().get('color')
            bodies = data.item().get('bodies')
            gbra = img_color.reshape([color_height, color_width, 4])
            img_orginal = gbra[:, :, 0:3]
            img_orginal = cv2.cvtColor(img_orginal, cv2.COLOR_BGR2RGB)
            for body in bodies:
                joints = body['joints']
                frames_data.append([img_orginal, joints])
                break
        except:
            continue
    
    if len(frames_data) == 0:
        return
    
    img_start = draw_body_cv2(frames_data[0][0].copy(), frames_data[0][1])
    img_end = draw_body_cv2(frames_data[-1][0].copy(), frames_data[-1][1])
    
    return img_start, img_end, \
        gr.update(visible=True, minimum=1, maximum=len(frames_data), step=1, value=1), \
                gr.update(visible=True, minimum=1, maximum=len(frames_data), step=1, value=len(frames_data))
    

def inference(net, input_data, device):
    """
    Perform inference using the given neural network and input data.

    Args:
        net (torch.nn.Module): The neural network model to use for inference.
        input_data (dict): A dictionary containing the input data and adjacency matrix.
            - 'data' (torch.Tensor): The input data tensor.
            - 'adj' (torch.Tensor): The adjacency matrix tensor.
        device (torch.device): The device to run the inference on (e.g., 'cpu' or 'cuda').

    Returns:
        float: The score obtained from the model's output.
    """
    with torch.no_grad():
        outputs = net(input_data['data'].to(device), input_data['adj'].to(device)).squeeze(1)
        score = outputs[0].item()
    return score


def predict_data(slider_start_idx, slider_end_idx):
    """
    Predicts the score for the given range of frames and updates the UI with the score and corresponding color.
    Args:
        slider_start_idx (int): The starting index of the slider (1-based index).
        slider_end_idx (int): The ending index of the slider (1-based index).
    Returns:
        gr.update: An object containing the predicted score and the corresponding color for the UI update.
                   If the end index is not greater than the start index, returns a score of -1 and the default color.
    """
    global net, device, frames_data, config, joints_names
    
    color = '#ff0c00'
    slider_start_idx -= 1
    slider_end_idx -= 1
    if slider_end_idx > slider_start_idx:
        sequence = []
        for _, data_3d in frames_data[slider_start_idx:slider_end_idx]:
            joints = []
            for joint_name in joints_names.keys():
                x, y, z = data_3d.get(joint_name)['3d_position']
                joints.append([x, y, z])
            sequence.append(joints)
        data_array = np.asarray(sequence).transpose(2, 1, 0)
        data = inference_preprocessing(data_array, config.data.dataset.test.window_size)
        input_data = {
            'data': data, 'adj': create_graph_adjacency(n_nodes=25),
        }
        score = inference(net, input_data, device)
        score = score * 100
        hydra.utils.log.info(f"Predicted score: {score}")
        
        if 0 < score <= 25:
            color = '#ff0c00'
        if 25 < score <= 50:
            color = '#ff8700'
        if 50 < score <= 75:
            color = '#e8ff00'
        if 75 < score <= 100:
            color = '#04ff00'
            
        return gr.update(value=score, color=color)
        
    return gr.update(value=-1, color=color)


def draw_img_start(slider_start, slider_end):
    """
    Draws an image based on the start and end positions of sliders.

    Parameters:
    slider_start (int): The starting position of the slider.
    slider_end (int): The ending position of the slider.

    Returns:
    numpy.ndarray or None: The image with the body drawn if slider_end is greater than slider_start, otherwise None.
    """
    if slider_end > slider_start:
        img_show = draw_body_cv2(frames_data[slider_start-1][0].copy(), frames_data[slider_start-1][1])
        return img_show
    return None


def draw_img_end(slider_start, slider_end):
    """
    Draws an image at the end of a slider range if the end is greater than the start.

    Args:
        slider_start (int): The starting position of the slider.
        slider_end (int): The ending position of the slider.

    Returns:
        numpy.ndarray or None: The image with the body drawn if slider_end is greater than slider_start, otherwise None.
    """
    if slider_end > slider_start:
        img_show = draw_body_cv2(frames_data[slider_end-1][0].copy(), frames_data[slider_end-1][1])
        return img_show
    return None


"""
Main function to run the demo using Hydra for configuration management and Gradio for the user interface.
Args:
    cfg (DictConfig): Configuration object created by Hydra.
Global Variables:
    net: The neural network model loaded with weights.
    device: The device (CPU or GPU) on which the model will run.
    config: The configuration object passed to the function.
    joints_names: The names of the body joints used in the model.
Gradio Interface:
    - Input:
        - input_file: Textbox for the data path.
        - btn_load_data: Button to load data.
        - btn_predict: Button to predict the score.
        - slider_start: Slider to select the starting frame (initially hidden).
        - slider_end: Slider to select the ending frame (initially hidden).
    - Output:
        - output_score: Label to display the predicted score.
        - im_start: Image to display the starting frame.
        - im_end: Image to display the ending frame.
Callbacks:
    - btn_load_data.click: Calls `load_data` function with `input_file` as input and updates `im_start`, `im_end`, `slider_start`, and `slider_end`.
    - btn_predict.click: Calls `predict_data` function with `slider_start` and `slider_end` as inputs and updates `output_score`.
    - slider_start.release: Calls `draw_img_start` function with `slider_start` and `slider_end` as inputs and updates `im_start`.
    - slider_end.release: Calls `draw_img_end` function with `slider_start` and `slider_end` as inputs and updates `im_end`.
Launch:
    - Launches the Gradio interface with the specified configuration options.
"""
@hydra.main(version_base="1.3", config_path="../", config_name="config_demo.yaml")
def main(cfg):
    global net, device, config, joints_names
    print_config_tree(cfg, resolve=True, save_to_file=False)
    
    config = cfg
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_model_weights(cfg, device)
    _, joints_names = get_body_parts()

    with gr.Blocks() as demo:
        with gr.Row():
            with gr.Column():
                input_file = gr.Textbox(label='Data path')
                btn_load_data = gr.Button(value="Load data")
                btn_predict = gr.Button(value="Predict")
            with gr.Column():
                output_score = gr.Label(label='Predicted score')
        with gr.Row():
            slider_start = gr.Slider(minimum=1, maximum=100, step=1, value=1, label="Starting frame", visible=False)
            slider_end = gr.Slider(minimum=1, maximum=100, step=1, value=1, label="Ending frame", visible=False)
        with gr.Row():
            im_start = gr.Image()
            im_end = gr.Image()
        
        btn_load_data.click(load_data, inputs=[input_file], outputs=[im_start, im_end, slider_start, slider_end])
        btn_predict.click(predict_data, inputs=[slider_start, slider_end], outputs=[output_score])
        slider_start.release(draw_img_start, inputs=[slider_start, slider_end], outputs=[im_start], api_name="draw_img_start")
        slider_end.release(draw_img_end, inputs=[slider_start, slider_end], outputs=[im_end], api_name="draw_img_end")
    
    demo.queue().launch(
        inbrowser=cfg.gradio.inbrowser,
        share=cfg.gradio.share,
        server_name=cfg.gradio.server_name,
        server_port=cfg.gradio.server_port,
    )

       
if __name__ == "__main__":
    main()