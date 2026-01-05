import glob
from math import sqrt
import os
import cv2
from sklearn.metrics import root_mean_squared_error
import torch
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from scipy.interpolate import interp1d
import torch.nn.functional as F


def plot_scores(test_pred, test_gt, path_save, exp_name):
    """
    Plots and saves a comparison of predicted and ground truth quality scores.
    Parameters:
    test_pred (list or np.array): Predicted quality scores.
    test_gt (list or np.array): Ground truth quality scores.
    path_save (str): Directory path where the plot will be saved.
    exp_name (str): Name of the experiment, used as the filename for the saved plot.
    Returns:
    int: Returns -1 if test_pred is empty, otherwise None.
    The plot includes:
    - Mean Absolute Deviation (MAD)
    - Mean Absolute Percentage Error (MAPE)
    - Root Mean Squared Error (RMSE)
    """
    if len(test_pred) == 0:
        return -1
    
    # Compute test metrics
    mad_test = np.mean(abs(test_pred-test_gt))
    mape_test = np.mean(abs((test_gt-test_pred)/(test_gt+10e-8)) * 100)
    rmse_test = sqrt(root_mean_squared_error(test_pred, test_gt))
    
    # Create the plot
    plt.figure(figsize=(8, 4))
    fontsize = 8
    markersize = 3

    plt.plot(test_pred, 's', color='red', label='Prediction', linestyle='None', alpha=0.5, markersize=markersize)
    plt.plot(test_gt, 'o', color='green', label='Quality Score', alpha=0.4, markersize=markersize)
    plt.title('Test | Normalized (MAD: {:.5f}, MAPE: {:.5f}, RMSD: {:.5f})'.format(mad_test, mape_test, rmse_test), fontsize=fontsize)
    plt.ylim([-0.1, 1.1])
    plt.xlabel('Sequence Number', fontsize=fontsize)
    plt.ylabel('Quality Scale', fontsize=fontsize)
    plt.legend(loc=3, prop={'size': fontsize})

    # Save the plot
    plt.tight_layout()
    os.makedirs(path_save, exist_ok=True)
    plt.savefig(f'{path_save}/{exp_name}.png', dpi=300)
    plt.cla()

    
def read_positions_kinect_kimore(path):
    """
    Reads and processes position data from a Kinect sensor in the KIMORE dataset.

    Args:
        path (str): The file path to the position data file.

    Returns:
        np.ndarray: A numpy array of shape (N, 25, 4) where N is the number of frames,
                    25 is the number of joints, and 4 represents the x, y, z coordinates
                    and confidence value for each joint.
    """
    with open(path, 'r') as file:
        data = file.readlines()
    lines = []
    for line in data:
        if line != '\n':
            lines.append(line)
    sequence = []
    for line in lines:
        sequence += [line.replace(',\n', '')]
    sequence = np.asarray(','.join(sequence).split(','), dtype=float).reshape((-1, 25, 4))
    return sequence


def create_graph_adjacency(n_nodes):
    """
    Creates an adjacency matrix for a predefined graph structure.

    Args:
        n_nodes (int): The number of nodes in the graph.

    Returns:
        torch.Tensor: A tensor representing the adjacency matrix of the graph.
    """
    adjacency_predefined_graph = [[1, 16, 12],[20, 0],[3, 20],[2],[20, 5],[4, 6],[5, 7, 22],[6, 21],[20, 9],[8, 10],[9, 11, 24],[10, 23],[0, 13],[12, 14],[13, 15],[14],[0, 17],[16, 18],[17, 19],[18],[2, 1, 8, 4],[7],[6],[11],[10]]
    adjacency_skeleton = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        x = adjacency_predefined_graph[i]
        adjacency_skeleton[i][i] = 1
        for j in x:
            adjacency_skeleton[i][j] = 1
    adj = torch.from_numpy(adjacency_skeleton).float()
    return adj


def get_body_parts():
    """
    Returns a list of body part indices and a dictionary mapping body part names to their respective indices.
    The function defines indices for various body parts and returns them in a list. Additionally, it provides a 
    dictionary that maps body part names to their corresponding indices.
    Returns:
        tuple: A tuple containing:
            - body_part (list): A list of indices representing different body parts.
            - NAMES (dict): A dictionary mapping body part names (str) to their respective indices (int).
    """
    index_Spine_Base = 0
    index_Spine_Mid = 4
    index_Neck = 8
    index_Head = 12  
    index_Shoulder_Left = 16
    index_Elbow_Left = 20
    index_Wrist_Left = 24
    index_Hand_Left = 28
    index_Shoulder_Right = 32
    index_Elbow_Right = 36
    index_Wrist_Right = 40
    index_Hand_Right = 44
    index_Hip_Left = 48
    index_Knee_Left = 52
    index_Ankle_Left = 56
    index_Foot_Left = 60  
    index_Hip_Right = 64
    index_Knee_Right = 68
    index_Ankle_Right = 72
    index_Foot_Right = 76  
    index_Spine_Shoulder = 80
    index_Tip_Left = 84  
    index_Thumb_Left = 88  
    index_Tip_Right = 92  
    index_Thumb_Right = 96  

    body_part = [
        index_Spine_Base,
        index_Spine_Mid,
        index_Neck,
        index_Head,
        index_Shoulder_Left,
        index_Elbow_Left,
        index_Wrist_Left,
        index_Hand_Left,
        index_Shoulder_Right,
        index_Elbow_Right,
        index_Wrist_Right,
        index_Hand_Right,
        
        index_Hip_Left,
        index_Knee_Left,
        index_Ankle_Left,
        index_Foot_Left,
        
        index_Hip_Right,
        index_Knee_Right,
        index_Ankle_Right,
        index_Foot_Right,
        
        index_Ankle_Right,
        index_Spine_Shoulder,
        index_Tip_Left,
        index_Thumb_Left,
        index_Tip_Right,
        index_Thumb_Right,
    ]

    NAMES = {
        'SpineBase': 0,
        'SpineMid': 1,
        'Neck': 2,
        'Head': 3,
        'ShoulderLeft': 4,
        'ElbowLeft': 5,
        'WristLeft': 6,
        'HandLeft': 7,
        'ShoulderRight': 8,
        'ElbowRight': 9,
        'WristRight': 10,
        'HandRight': 11,
        'HipLeft': 12,
        'KneeLeft': 13,
        'AnkleLeft': 14,
        'FootLeft': 15,
        'HipRight': 16,
        'KneeRight': 17,
        'AnkleRight': 18,
        'FootRight': 19,
        'SpineShoulder': 20,
        'HandTipLeft': 21,
        'ThumbLeft': 22,
        'HandTipRight': 23,
        'ThumbRight': 24,
    }

    return body_part, NAMES
    
    
def _rot_y(rot):
    """
    Create a rotation matrix for Y-axis rotation.
    Args:
        rot (torch.Tensor): Tensor of shape (T, 1), containing rotation angles in radians.
    Returns:
        torch.Tensor: Rotation matrices of shape (T, 3, 3).
    """
    cos_r, sin_r = rot.cos(), rot.sin()  # T,1
    zeros = torch.zeros(rot.shape[0], 1)  # T,1
    ones = torch.ones(rot.shape[0], 1)  # T,1
    ry1 = torch.stack((cos_r, zeros, -sin_r), dim=-1)  # T,1,3
    ry2 = torch.stack((zeros, ones, zeros), dim=-1)    # T,1,3
    ry3 = torch.stack((sin_r, zeros, cos_r), dim=-1)   # T,1,3
    ry = torch.cat((ry1, ry2, ry3), dim=1)             # T,3,3
    return ry


def random_rot_y(data_torch):
    """
    Apply a random Y-axis rotation to skeleton sequence data.
    Args:
        data_torch: Input data of shape (3, 25, 120).
    Returns:
        torch.Tensor: Rotated data of shape (3, 25, 120).
    """
    # Generate a random single angle for Y-axis rotation
    rot = torch.zeros(1).uniform_(-torch.pi, torch.pi)
    C, V, T = data_torch.shape
    # Create a rotation tensor with the same angle for all time steps
    rot = torch.stack([rot] * T, dim=0)  # T,1
    rot = _rot_y(rot)  # T,3,3 (Y-axis rotation)
    # Apply the rotation
    data_torch = data_torch.permute(2, 0, 1).contiguous().view(T, C, V)  # T,3,V
    data_torch = torch.matmul(rot, data_torch)  # Rotate
    data_torch = data_torch.view(T, C, V).permute(1, 2, 0).contiguous()  # Restore to (3, 25, 120)
    return data_torch


def scaler_on_sequence(sequence, is_mixmax=True):
    """
    Scales the input sequence either using Min-Max scaling or Z-score normalization.

    Parameters:
    sequence (numpy.ndarray): A 3D numpy array with shape (3, N, M) where the first dimension represents 
                              the x, y, and z coordinates respectively.
    is_mixmax (bool): If True, applies Min-Max scaling. If False, applies Z-score normalization. Default is True.

    Returns:
    numpy.ndarray: The scaled sequence with the same shape as the input.
    """
    if is_mixmax:
        min_x, max_x, min_y, max_y, min_z, max_z = calculate_min_max(sequence)
        sequence[0, :, :] = (sequence[0, :, :] - min_x) / (max_x - min_x)
        sequence[1, :, :] = (sequence[1, :, :] - min_y) / (max_y - min_y)
        sequence[2, :, :] = (sequence[2, :, :] - min_z) / (max_z - min_z)
    else:
        mean_x, std_x, mean_y, std_y, mean_z, std_z = calculate_mean_std(sequence)
        sequence[0, :, :] = (sequence[0, :, :] - mean_x) / std_x
        sequence[1, :, :] = (sequence[1, :, :] - mean_y) / std_y
        sequence[2, :, :] = (sequence[2, :, :] - mean_z) / std_z
    return sequence


def calculate_min_max(sequence):
    """
    Calculate the minimum and maximum values for each dimension (x, y, z) in a given sequence.

    Args:
        sequence (numpy.ndarray): A 3D numpy array with shape (3, M, N) where M and N are the dimensions of the sequence.

    Returns:
        tuple: A tuple containing six elements:
            - min_x (float): Minimum value in the x-dimension.
            - max_x (float): Maximum value in the x-dimension.
            - min_y (float): Minimum value in the y-dimension.
            - max_y (float): Maximum value in the y-dimension.
            - min_z (float): Minimum value in the z-dimension.
            - max_z (float): Maximum value in the z-dimension.
    """
    min_x, max_x = sequence[0, :, :].min(), sequence[0, :, :].max()
    min_y, max_y = sequence[1, :, :].min(), sequence[1, :, :].max()
    min_z, max_z = sequence[2, :, :].min(), sequence[2, :, :].max()
    return min_x, max_x, min_y, max_y, min_z, max_z


def calculate_mean_std(sequence):
    """
    Calculate the mean and standard deviation for each channel in a 3D sequence.

    Parameters:
    sequence (numpy.ndarray): A 3D numpy array with shape (3, height, width), 
                              where the first dimension represents the channels.

    Returns:
    tuple: A tuple containing the mean and standard deviation for each channel 
           in the order (mean_x, std_x, mean_y, std_y, mean_z, std_z).
    """
    mean_x, std_x = sequence[0, :, :].mean(), sequence[0, :, :].std()
    mean_y, std_y = sequence[1, :, :].mean(), sequence[1, :, :].std()
    mean_z, std_z = sequence[2, :, :].mean(), sequence[2, :, :].std()
    return mean_x, std_x, mean_y, std_y, mean_z, std_z


def speed_up_down_function(sequence, scale_factor):
    """
    Applies temporal scaling to speed up or slow down a sequence.
    Args:
        sequence (numpy.ndarray): Input sequence of shape (3, 25, 100).
        scale_factor (float): Scaling factor (>1 for speed-up, <1 for slow-down).
    Returns:
        numpy.ndarray: Augmented sequence with new temporal length.
    """
    # Original time points
    original_time = np.linspace(0, 1, sequence.shape[-1])
    
    # New time points for resampling
    new_length = int(sequence.shape[-1] * scale_factor)
    new_time = np.linspace(0, 1, new_length)
    
    # Resampling along the time axis
    resampled_sequence = np.zeros((sequence.shape[0], sequence.shape[1], new_length))
    for i in range(sequence.shape[0]):  # x, y, z
        for j in range(sequence.shape[1]):  # joints
            interp_func = interp1d(original_time, sequence[i, j, :], kind='quadratic', fill_value="extrapolate")
            resampled_sequence[i, j, :] = interp_func(new_time)
    return resampled_sequence


def preprocessing(data_numpy, p_interval, window, random_rot, speed_up_down=[1.0]):
    """
    Preprocess the input data by cropping, scaling, and optionally applying random rotation.
    Parameters:
    data_numpy (numpy.ndarray): Input data array of shape (C, V, T).
    p_interval (list): List containing one or two float values representing the proportion of the data to keep.
    window (int): The target length of the time dimension after interpolation.
    random_rot (bool): Whether to apply random rotation to the data.
    speed_up_down (list, optional): List containing one or two float values representing the range of speed scaling factors. Default is [1.0].
    Returns:
    numpy.ndarray: Preprocessed data array of shape (C, window, V, 1).
    """
    data_numpy = np.array(data_numpy)
    nonzero_indices = np.where(np.any(data_numpy != 0, axis=(0, 1)))[0]
    valid_frame_num = nonzero_indices[-1] + 1 if nonzero_indices.size > 0 else 0
    
    C, V, T = data_numpy.shape
    begin = 0
    end = int(valid_frame_num)
    valid_size = end - begin
    if len(p_interval) == 1:
        p = p_interval[0]
        bias = int((1 - p) * valid_size / 2)
        data = data_numpy[:, :, begin + bias : end - bias]
        cropped_length = data.shape[2]
        if len(speed_up_down) > 1:
            data = speed_up_down_function(data, scale_factor=np.random.uniform(speed_up_down[0], speed_up_down[1]))
            cropped_length = data.shape[2]
    else:
        p = np.random.rand(1) * (p_interval[1] - p_interval[0]) + p_interval[0]
        cropped_length = np.minimum(np.maximum(int(np.floor(valid_size * p)), int(3/4 * T)), valid_size)
        bias = np.random.randint(0, valid_size - cropped_length + 1)
        data = data_numpy[:, :, begin + bias : begin + bias + cropped_length]
        if len(speed_up_down) > 1:
            data = speed_up_down_function(data, scale_factor=np.random.uniform(speed_up_down[0], speed_up_down[1]))
            cropped_length = data.shape[2]

    data = torch.tensor(data, dtype=torch.float)
    data = data.contiguous().view(C * V, cropped_length)  # Ensure contiguous memory
    data = data[None, None, :, :]  # Add batch and channel dimensions
    data = F.interpolate(data, size=(C * V, window), mode="bilinear", align_corners=False).squeeze()
    data = data.view(C, V, window)  # Reshape to (C, V, window)
    if random_rot:
        data = random_rot_y(data)
    data -= data[:, 0:1, 0:1]
    data = data.numpy().transpose(0, 2, 1)[:, :, :, np.newaxis]
    return data


def inference_preprocessing(data, window):
    C, V, T = data.shape
    data = torch.tensor(data, dtype=torch.float)
    data = data.contiguous().view(C * V, T)  # Ensure contiguous memory
    data = data[None, None, :, :]  # Add batch and channel dimensions
    data = F.interpolate(data, size=(C * V, window), mode="bilinear", align_corners=False).squeeze()
    data = data.view(C, V, window)  # Reshape to (C, V, window)
    data -= data[:, 0:1, 0:1]
    data = data.numpy().transpose(0, 2, 1)[:, :, :, np.newaxis]
    return torch.tensor(data, dtype=torch.float).unsqueeze(0)


def draw_bone_3d(ax, color, joint0, joint1):
    """
    Draws a 3D bone between two joints on a given matplotlib 3D axis.

    Parameters:
    ax (matplotlib.axes._subplots.Axes3DSubplot): The 3D axis to draw the bone on.
    color (str or tuple): The color of the bone.
    joint0 (tuple): The (x, y, z) coordinates of the first joint.
    joint1 (tuple): The (x, y, z) coordinates of the second joint.

    Returns:
    None
    """
    joints3d_0_x, joints3d_0_y, joints3d_0_z = joint0
    joints3d_1_x, joints3d_1_y, joints3d_1_z = joint1
    X = [joints3d_0_x, joints3d_1_x]
    Y = [joints3d_0_y, joints3d_1_y]
    Z = [joints3d_0_z, joints3d_1_z]
    try:
        ax.scatter(X, Y, Z, color=color)
        ax.plot(X, Y, Z, color=color)
    except:
        pass
    
    
def draw_3d(ax, NAMES, joints, color='Blue'):
    """
    Draws a 3D skeleton on the given axes.

    Parameters:
    ax (matplotlib.axes._subplots.Axes3DSubplot): The 3D axes to draw on.
    NAMES (dict): A dictionary mapping joint names to their indices in the joints array.
    joints (list or array): A list or array of joint coordinates.
    color (str, optional): The color of the bones. Default is 'Blue'.

    The function draws the following bones:
    - Torso: Head to Neck, Neck to SpineShoulder, SpineShoulder to SpineMid, SpineMid to SpineBase,
      SpineShoulder to ShoulderRight, SpineShoulder to ShoulderLeft, SpineBase to HipRight, SpineBase to HipLeft.
    - Right Arm: ShoulderRight to ElbowRight, ElbowRight to WristRight.
    - Left Arm: ShoulderLeft to ElbowLeft, ElbowLeft to WristLeft.
    - Right Leg: HipRight to KneeRight, KneeRight to AnkleRight.
    - Left Leg: HipLeft to KneeLeft, KneeLeft to AnkleLeft.
    """
    # Torso
    draw_bone_3d(ax, color, joints[NAMES['Head']], joints[NAMES['Neck']])
    draw_bone_3d(ax, color, joints[NAMES['Neck']], joints[NAMES['SpineShoulder']])
    draw_bone_3d(ax, color, joints[NAMES['SpineShoulder']], joints[NAMES['SpineMid']])
    draw_bone_3d(ax, color, joints[NAMES['SpineMid']], joints[NAMES['SpineBase']])
    draw_bone_3d(ax, color, joints[NAMES['SpineShoulder']], joints[NAMES['ShoulderRight']])
    draw_bone_3d(ax, color, joints[NAMES['SpineShoulder']], joints[NAMES['ShoulderLeft']])
    draw_bone_3d(ax, color, joints[NAMES['SpineBase']], joints[NAMES['HipRight']])
    draw_bone_3d(ax, color, joints[NAMES['SpineBase']], joints[NAMES['HipLeft']])
    # Right Arm    
    draw_bone_3d(ax, color, joints[NAMES['ShoulderRight']], joints[NAMES['ElbowRight']])
    draw_bone_3d(ax, color, joints[NAMES['ElbowRight']], joints[NAMES['WristRight']])
    # Left Arm
    draw_bone_3d(ax, color, joints[NAMES['ShoulderLeft']], joints[NAMES['ElbowLeft']])
    draw_bone_3d(ax, color, joints[NAMES['ElbowLeft']], joints[NAMES['WristLeft']])
    # Right Leg
    draw_bone_3d(ax, color, joints[NAMES['HipRight']], joints[NAMES['KneeRight']])
    draw_bone_3d(ax, color, joints[NAMES['KneeRight']], joints[NAMES['AnkleRight']])
    # Left Leg
    draw_bone_3d(ax, color, joints[NAMES['HipLeft']], joints[NAMES['KneeLeft']])
    draw_bone_3d(ax, color, joints[NAMES['KneeLeft']], joints[NAMES['AnkleLeft']])
    
   
def draw_body_bone_cv2(image, color, joint0, joint1, thickness = 8):
    joints2d_0_x, joints2d_0_y = joint0['2d_position']
    joints2d_1_x, joints2d_1_y = joint1['2d_position']
    try:
        start = (int(joints2d_0_x), int(joints2d_0_y))
        end = (int(joints2d_1_x), int(joints2d_1_y))
        return cv2.line(image, start, end, color, thickness)
    except:
        return image
   
def draw_body_cv2(image, joints, color=(255, 0, 0)):
    # Torso
    image = draw_body_bone_cv2(image, color, joints['Head'], joints['Neck'])
    image = draw_body_bone_cv2(image, color, joints['Neck'], joints['SpineShoulder'])
    image = draw_body_bone_cv2(image, color, joints['SpineShoulder'], joints['SpineMid'])
    image = draw_body_bone_cv2(image, color, joints['SpineMid'], joints['SpineBase'])
    image = draw_body_bone_cv2(image, color, joints['SpineShoulder'], joints['ShoulderRight'])
    image = draw_body_bone_cv2(image, color, joints['SpineShoulder'], joints['ShoulderLeft'])
    image = draw_body_bone_cv2(image, color, joints['SpineBase'], joints['HipRight'])
    image = draw_body_bone_cv2(image, color, joints['SpineBase'], joints['HipLeft'])

    # Right Arm    
    image = draw_body_bone_cv2(image, color, joints['ShoulderRight'], joints['ElbowRight'])
    image = draw_body_bone_cv2(image, color, joints['ElbowRight'], joints['WristRight'])
    if len(joints) == 25:
        image = draw_body_bone_cv2(image, color, joints['WristRight'], joints['HandRight'])
        image = draw_body_bone_cv2(image, color, joints['HandRight'], joints['HandTipRight'])
        image = draw_body_bone_cv2(image, color, joints['WristRight'], joints['ThumbRight'])

    # Left Arm
    image = draw_body_bone_cv2(image, color, joints['ShoulderLeft'], joints['ElbowLeft'])
    image = draw_body_bone_cv2(image, color, joints['ElbowLeft'], joints['WristLeft'])
    if len(joints) == 25:
        image = draw_body_bone_cv2(image, color, joints['WristLeft'], joints['HandLeft'])
        image = draw_body_bone_cv2(image, color, joints['HandLeft'], joints['HandTipLeft'])
        image = draw_body_bone_cv2(image, color, joints['WristLeft'], joints['ThumbLeft'])

    # Right Leg
    image = draw_body_bone_cv2(image, color, joints['HipRight'], joints['KneeRight'])
    image = draw_body_bone_cv2(image, color, joints['KneeRight'], joints['AnkleRight'])
    if len(joints) == 25:
        image = draw_body_bone_cv2(image, color, joints['AnkleRight'], joints['FootRight'])

    # Left Leg
    image = draw_body_bone_cv2(image, color, joints['HipLeft'], joints['KneeLeft'])
    image = draw_body_bone_cv2(image, color, joints['KneeLeft'], joints['AnkleLeft'])
    if len(joints) == 25:
        image = draw_body_bone_cv2(image, color, joints['AnkleLeft'], joints['FootLeft'])
    return image


def interpolate_sequence(data, target_length):
    """
    Interpolates a single skeleton sequence to the target sequence length.
    Args:
        data: Array of shape (sequence_length, 25, 3).
        target_length: The desired sequence length after interpolation.
    Returns:
        Array of shape (target_length, 25, 3).
    """
    sequence_length, num_joints, num_coords = data.shape
    x_original = np.linspace(0, 1, sequence_length)
    x_target = np.linspace(0, 1, target_length)
    interpolated = np.zeros((target_length, num_joints, num_coords))
    for joint in range(num_joints):
        for coord in range(num_coords):
            f = interp1d(x_original, data[:, joint, coord], kind='quadratic')
            interpolated[:, joint, coord] = f(x_target)
    return interpolated


def create_video(load_path, save_path):
    """
    Creates a video from a sequence of images in the specified directory and saves it to the given path.

    Args:
        load_path (str): The directory path where the input images are stored. The images should be in .png format.
        save_path (str): The file path where the output video will be saved. The video will be saved in .mp4 format.

    Returns:
        None
    """
    img_array = []
    images_paths = sorted(glob.glob(f'{load_path}/*.png'))
    for filename in images_paths:
        img = cv2.imread(filename)
        os.remove(filename)
        height, width, layers = img.shape
        size = (width, height)
        img_array.append(img)
    out = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), 20, size)
    for i in range(len(img_array)):
        out.write(img_array[i])
    out.release()
    

def save_sequence_images(path_save_sequence_images, sequence_interpolated, NAMES, min_x, max_x, min_y, max_y, min_z, max_z):
    """
    Save a sequence of 3D joint images to the specified directory.

    Parameters:
    path_save_sequence_images (str): The directory path where the images will be saved.
    sequence_interpolated (list): A list of 3D joint coordinates for each frame in the sequence.
    NAMES (list): A list of joint names.
    min_x (float): Minimum x-axis limit for the 3D plot.
    max_x (float): Maximum x-axis limit for the 3D plot.
    min_y (float): Minimum y-axis limit for the 3D plot.
    max_y (float): Maximum y-axis limit for the 3D plot.
    min_z (float): Minimum z-axis limit for the 3D plot.
    max_z (float): Maximum z-axis limit for the 3D plot.

    Returns:
    None
    """
    fig_3d = plt.figure()
    ax_3d = fig_3d.add_subplot(1, 1, 1, projection="3d")
    ax_3d.view_init(elev=100, azim=-91)
    for i, joints3d in tqdm(enumerate(sequence_interpolated), total=len(sequence_interpolated)):
        draw_3d(ax_3d, NAMES, joints3d)
        ax_3d.set_xlim([min_x, max_x])
        ax_3d.set_ylim([min_y, max_y])
        ax_3d.set_zlim([min_z, max_z])
        plt.savefig(os.path.join(path_save_sequence_images, '{:0>6d}.png'.format(i)))
        ax_3d.cla()
