'''
Descripttion: 
version: 
Author: tjhan
Date: 2022-8-2 16:44:04
LastEditors: tjhan
LastEditTime: 2022-8-2 19:45:12
'''
# HED-UNet for fault segmentation
# Combining Holistically-Nested Edge Detection with U-Net architecture
# Side branches output from encoder levels for multi-scale supervision

import numpy as np
import tensorflow as tf
from keras.models import *
from keras.layers import *
from keras.optimizers import *
import keras.backend as K

def se_block(in_feature, ratio):
    channel = in_feature.shape[-1]

    x = GlobalAveragePooling3D()(in_feature)
    x = Reshape([1, 1, 1, channel])(x)
    x = Conv3D(filters=channel // ratio, kernel_size=1, strides=1)(x)
    x = Activation('relu')(x)
    x = Conv3D(filters=channel, kernel_size=1, strides=1)(x)
    x = Activation('sigmoid')(x)
    out = Multiply()([in_feature, x])
    return out


def side_branch(x, factor):
    x = Conv3D(1, (1, 1, 1), activation=None, padding='same')(x)
    
    if factor > 1:
        kernel_size = (2 * factor, 2 * factor, 2 * factor)
        x = Conv3DTranspose(1, kernel_size, strides=factor, padding='same', use_bias=False, activation=None)(x)
    return x


def hed_unet(pretrained_weights=None, input_size=(128, 128, 128, 1)):
    inputs = Input(input_size)
    
    # =================== ENCODER ===================
    # Level 1 (128x128x128)
    conv1 = Conv3D(16, (3, 3, 3), activation='relu', padding='same')(inputs)
    conv1 = Conv3D(16, (3, 3, 3), activation='relu', padding='same')(conv1)
    conv1 = Conv3D(16, (3, 3, 3), activation='relu', padding='same')(conv1)
    conv1 = se_block(conv1, 4)  # Add SE block
    # Side branch from encoder level 1
    side1 = side_branch(conv1, 1)  # No upsampling needed
    pool1 = MaxPooling3D(pool_size=(2, 2, 2))(conv1)

    # Level 2 (64x64x64)
    conv2 = Conv3D(32, (3, 3, 3), activation='relu', padding='same')(pool1)
    conv2 = Conv3D(32, (3, 3, 3), activation='relu', padding='same')(conv2)
    conv2 = Conv3D(32, (3, 3, 3), activation='relu', padding='same')(conv2)
    conv2 = se_block(conv2, 4)  # Add SE block
    # Side branch from encoder level 2
    side2 = side_branch(conv2, 2)  # 2x upsampling
    pool2 = MaxPooling3D(pool_size=(2, 2, 2))(conv2)

    # Level 3 (32x32x32)
    conv3 = Conv3D(64, (3, 3, 3), activation='relu', padding='same')(pool2)
    conv3 = Conv3D(64, (3, 3, 3), activation='relu', padding='same')(conv3)
    conv3 = se_block(conv3, 4)  # Add SE block
    # Side branch from encoder level 3
    side3 = side_branch(conv3, 4)  # 4x upsampling
    pool3 = MaxPooling3D(pool_size=(2, 2, 2))(conv3)

    # Level 4 (16x16x16)
    conv4 = Conv3D(128, (3, 3, 3), activation='relu', padding='same')(pool3)
    conv4 = Conv3D(128, (3, 3, 3), activation='relu', padding='same')(conv4)
    conv4 = se_block(conv4, 4)  # Add SE block
    # Side branch from encoder level 4
    side4 = side_branch(conv4, 8)  # 8x upsampling
    pool4 = MaxPooling3D(pool_size=(2, 2, 2))(conv4)

    # Level 5 - Bottleneck (8x8x8)
    conv5 = Conv3D(256, (3, 3, 3), activation='relu', padding='same')(pool4)
    conv5 = Conv3D(256, (3, 3, 3), activation='relu', padding='same')(conv5)
    conv5 = se_block(conv5, 4)  # Add SE block
    # Side branch from encoder level 5
    side5 = side_branch(conv5, 16)  # 16x upsampling

    # =================== DECODER ===================
    # Level 6 - Decoder 4 (16x16x16)
    up6 = concatenate([UpSampling3D(size=(2, 2, 2))(conv5), conv4], axis=-1)
    conv6 = Conv3D(128, (3, 3, 3), activation='relu', padding='same')(up6)
    conv6 = Conv3D(128, (3, 3, 3), activation='relu', padding='same')(conv6)
    conv6 = se_block(conv6, 4)  # Add SE block

    # Level 7 - Decoder 3 (32x32x32)
    up7 = concatenate([UpSampling3D(size=(2, 2, 2))(conv6), conv3], axis=-1)
    conv7 = Conv3D(64, (3, 3, 3), activation='relu', padding='same')(up7)
    conv7 = Conv3D(64, (3, 3, 3), activation='relu', padding='same')(conv7)
    conv7 = se_block(conv7, 4)  # Add SE block

    # Level 8 - Decoder 2 (64x64x64)
    up8 = concatenate([UpSampling3D(size=(2, 2, 2))(conv7), conv2], axis=-1)
    conv8 = Conv3D(32, (3, 3, 3), activation='relu', padding='same')(up8)
    conv8 = Conv3D(32, (3, 3, 3), activation='relu', padding='same')(conv8)
    conv8 = se_block(conv8, 4)  # Add SE block

    # Level 9 - Decoder 1 (128x128x128)
    up9 = concatenate([UpSampling3D(size=(2, 2, 2))(conv8), conv1], axis=-1)
    conv9 = Conv3D(16, (3, 3, 3), activation='relu', padding='same')(up9)
    conv9 = Conv3D(16, (3, 3, 3), activation='relu', padding='same')(conv9)
    conv9 = se_block(conv9, 4)  # Add SE block

    # =================== FUSION ===================
    # Concatenate all side branches from encoder
    fuse = Concatenate(axis=-1)([side1, side2, side3, side4, side5])
    fuse = Conv3D(1, (1, 1, 1), padding='same')(fuse)
    
    # Main output
    ofuse = Activation('sigmoid', name='ofuse')(fuse)
    
    # Individual side outputs with sigmoid activation for deep supervision
    side1_out = Activation('sigmoid', name='side1')(side1)
    side2_out = Activation('sigmoid', name='side2')(side2)
    side3_out = Activation('sigmoid', name='side3')(side3)
    side4_out = Activation('sigmoid', name='side4')(side4)
    side5_out = Activation('sigmoid', name='side5')(side5)

    # Model with multiple outputs for deep supervision
    model = Model(inputs=[inputs], 
                  outputs=[ofuse, side1_out, side2_out, side3_out, side4_out, side5_out])

    return model


def cross_entropy_balanced(y_true, y_pred):
    # Note: tf.nn.sigmoid_cross_entropy_with_logits expects y_pred is logits, 
    # Keras expects probabilities.
    # transform y_pred back to logits
    _epsilon = _to_tensor(K.epsilon(), y_pred.dtype.base_dtype)
    y_pred   = tf.clip_by_value(y_pred, _epsilon, 1 - _epsilon)
    y_pred   = tf.math.log(y_pred/ (1 - y_pred))
    
    y_true = tf.cast(y_true, tf.float32)

    count_neg = tf.reduce_sum(1. - y_true)
    count_pos = tf.reduce_sum(y_true)

    beta = count_neg / (count_neg + count_pos)

    pos_weight = beta / (1 - beta)

    cost = tf.nn.weighted_cross_entropy_with_logits(labels=y_true, logits=y_pred, pos_weight=pos_weight)

    cost = tf.reduce_mean(cost * (1 - beta))

    return tf.where(tf.equal(count_pos, 0.0), 0.0, cost)


def _to_tensor(x, dtype):
    """Convert the input `x` to a tensor of type `dtype`.
    # Arguments
    x: An object to be converted (numpy array, list, tensors).
    dtype: The destination type.
    # Returns
    A tensor.
    """
    x = tf.convert_to_tensor(x)
    if x.dtype != dtype:
        x = tf.cast(x, dtype)
    return x


def tversky_loss(y_true, y_pred):
    y_true_pos = K.flatten(y_true)
    y_pred_pos = K.flatten(y_pred)
    # TP
    true_pos = K.sum(y_true_pos * y_pred_pos)
    # FN
    false_neg = K.sum(y_true_pos * (1-y_pred_pos))
    # FP
    false_pos = K.sum((1-y_true_pos) * y_pred_pos)
    alpha = 0.8
    return 1 - (true_pos + K.epsilon())/(true_pos + alpha * false_neg + (1-alpha) * false_pos + K.epsilon())
def norm_loss(y_pred):
    loss = tf.norm(y_pred, ord=2)
    loss = tf.reduce_mean(loss)
    return loss


def loss_function(y_true, y_pred):
    factor = 1e-5
    
    # 组合多种损失函数
    bce_dice_loss = cross_entropy_balanced(y_true, y_pred) + dice_loss(y_true, y_pred)
    regularization_loss = factor * norm_loss(y_pred)
    f_loss = focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25)
    # four_loss = fourier_weight * my_fourier_loss(y_true, y_pred)
    
    # 合并所有损失
    loss = bce_dice_loss + regularization_loss + f_loss 
    # loss = dice_loss(y_true, y_pred) + regularization_loss
    return loss
    

def dice_loss(y_true, y_pred):
    intersection = tf.reduce_sum(tf.multiply(y_true, y_pred))
    union = tf.reduce_sum(tf.square(y_true)) + tf.reduce_sum(tf.square(y_pred))
    loss = 1. - 2 * intersection / (union + K.epsilon())
    return loss
def _to_tensor(x, dtype):
    """Convert the input `x` to a tensor of type `dtype`.
    # Arguments
    x: An object to be converted (numpy array, list, tensors).
    dtype: The destination type.
    # Returns
    A tensor.
    """
    x = tf.convert_to_tensor(x)
    if x.dtype != dtype:
        x = tf.cast(x, dtype)
    return x


def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25):
    """
    Focal Loss for binary classification
    FL(p_t) = -alpha * (1 - p_t)**gamma * log(p_t)
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        gamma: Focusing parameter (reduces the relative loss for well-classified examples)
        alpha: Weighting factor to balance positive/negative examples
    """
    # 裁剪预测值，避免log(0)导致的数值不稳定
    epsilon = K.epsilon()
    y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)
    
    # 计算focal loss
    p_t = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
    focal_weight = tf.pow(1 - p_t, gamma)
    
    # 应用alpha平衡因子
    alpha_t = tf.where(tf.equal(y_true, 1), alpha, 1 - alpha)
    
    # 计算交叉熵
    cross_entropy = -tf.math.log(p_t)
    
    # 计算focal loss
    loss = alpha_t * focal_weight * cross_entropy
    
    # 返回平均损失
    return tf.reduce_mean(loss)


def edge_consistency_loss(y_true, y_pred):
    """
    边缘一致性：确保预测边缘在空间上连续
    """
    # 计算梯度
    dy_true, dx_true, dz_true = tf.image.sobel_edges(y_true)
    dy_pred, dx_pred, dz_pred = tf.image.sobel_edges(y_pred)
    
    # 梯度L1损失
    grad_loss = tf.reduce_mean(tf.abs(dy_true - dy_pred)) + \
                tf.reduce_mean(tf.abs(dx_true - dx_pred)) + \
                tf.reduce_mean(tf.abs(dz_true - dz_pred))
    
    return grad_loss


# 修改主损失函数
def hed_fault_detection_loss_fixed(y_true, y_pred_list):
    """
    修正后的HED断层检测损失函数，移除了有问题的SSIM
    """
    if not isinstance(y_pred_list, list):
        y_pred_list = [y_pred_list]
    
    # 主输出(ofuse)的复合损失
    main_pred = y_pred_list[0]
    
    # 1. 平衡交叉熵 (解决类别不平衡)
    bce_loss = hed_balanced_cross_entropy_loss(y_true, main_pred)
    
    # 2. 边缘感知Focal Loss (强化难分类边缘)
    focal_loss_val = edge_focal_loss(y_true, main_pred, alpha=0.25, gamma=2.0)
    
    # 3. 修正后的边缘连续性损失 (保证边缘连续性)
    continuity_loss = edge_consistency_loss(y_true, main_pred)
    
    # 4. Dice Loss (提高分割质量)
    dice_loss_val = dice_loss(y_true, main_pred)
    
    # # 5. 自适应边缘损失 (动态权重调整)
    # adaptive_loss_val = adaptive_edge_loss(y_true, main_pred)
    
    # 主输出总损失
    main_loss = (
        1.0 * bce_loss + 
        0.5 * focal_loss_val + 
        0.2 * continuity_loss + 
        0.3 * dice_loss_val 
    )
    
    # 如果有侧输出，添加深度监督
    if len(y_pred_list) > 1:
        side_loss = 0.0
        side_weights = [0.5, 0.4, 0.3, 0.2, 0.1]  # 不同层的权重
        
        for i, (side_pred, weight) in enumerate(zip(y_pred_list[1:], side_weights)):
            side_loss += weight * hed_balanced_cross_entropy_loss(y_true, side_pred)
        
        total_loss = main_loss + 0.3 * side_loss
    else:
        total_loss = main_loss
    
    return total_loss
