import copy
import math
import os
import random
from queue import Queue

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torch_dct as dct
import torchvision.transforms as transforms
import torchvision.transforms.functional as Fl
from PIL import Image
from scipy import stats as st
from tqdm import tqdm

from psnr_and_ssim import psnrloss, ssim, mse_w_w_tensor, mse_w_w, psnrloss_tensor, mse
import pytorch_ssim_change as pytorch_ssim

from SIT.attack import SIA

from generate_wm import (
    generate_watermark,
    generate_watermark_ori,
    action_move,
    generate_watermark_determined,
    generate_watermark_small
)
from utils import clamp


class WDNet_WV(object):
    def __init__(self, model, args, epsilon, start_epsilon, step_alpha, upper_limit, lower_limit):
        self.model = model
        self.epsilon = epsilon
        self.start_epsilon = start_epsilon
        self.step_alpha = step_alpha
        self.upper_limit = upper_limit
        self.lower_limit = lower_limit
        self.args = args
        self.model_name = 'WDNet'
        self.ssimloss = pytorch_ssim.SSIM().cuda()

        self.simulator = SIA(
            model, epsilon=epsilon, alpha=1.6/255,
            epoch=10, decay=1.0,
            num_copies=20, num_block=3
        )

    def Remove_no_grad(self, wm):
        with torch.no_grad():
            clean_pred, clean_mask, alpha, w, _ = self.model(wm)
            return clean_pred, clean_mask

    def Clean(self, new_img):
        clean_pred, clean_mask, alpha, w, _ = self.model(new_img)
        return clean_pred, clean_mask

    def RN(self, img_source, logo_path, seed):
        random_noise = torch.zeros_like(img_source).cuda()
        for i in range(len(self.epsilon)):
            random_noise[:, i, :, :].uniform_(-self.start_epsilon[i][0][0].item(), self.start_epsilon[i][0][0].item())
        wm_r = clamp(img_source + random_noise, self.lower_limit, self.upper_limit)
        wm_r, _ = generate_watermark_ori(wm_r, logo_path, seed)
        wm_r = torch.unsqueeze(wm_r.cuda(), 0)
        random_pred, clean_mask, alpha, w, _ = self.model(wm_r)
        return wm_r, random_pred, clean_mask

    def IWV(self, img_source, logo_path, seed):
        mask_black = torch.zeros((1, 256, 256)).cuda()
        mask_black = torch.unsqueeze(mask_black, 0)

        delta2 = torch.zeros_like(img_source).cuda()
        delta2.requires_grad = True

        for i in range(self.args.attack_iter):
            start_pred_target, start_mask, start_alpha, start_w, start_I_watermark = self.model(img_source + delta2)
            loss = 2 * F.mse_loss(img_source.data, start_pred_target.float()) + F.mse_loss(mask_black.data,
                                                                                           start_mask.float())
            loss.backward()
            grad = -delta2.grad.detach()
            d = delta2
            d = clamp(d + self.step_alpha * torch.sign(grad), -self.epsilon, self.epsilon)
            delta2.data = d
            delta2.grad.zero_()

        img_logo, mask = generate_watermark_ori(img_source, logo_path, seed)
        adv2 = clamp(img_logo + delta2, self.lower_limit, self.upper_limit)
        adv2_pred, adv2_mask, alpha, w, _ = self.model(adv2)
        return img_logo, adv2, adv2_pred, adv2_mask, mask

    def markpainting(self, img_source, logo_path, seed, t, loss_network):
        target_source = img_source.clone().detach().cuda()
        img_logo, mask, rotate_angle, logo_height, logo_width, alpha, start_height, start_width = generate_watermark_small(
            img_source, logo_path, seed)

        img_source = torch.unsqueeze(img_logo.cuda(), 0).type(torch.float32)
        img_source.requires_grad = True

        delta1 = (torch.zeros_like(img_source).cuda() + torch.rand(img_source.size()).cuda() * 0.0001).cuda()
        delta1.requires_grad = True

        for i in range(self.args.attack_iter):
            target_feature = loss_network((target_source) * torch.from_numpy(mask[0] / 256).cuda().float())
            start_pred_target, start_mask, start_alpha, start_w, start_I_watermark = self.model(
                (img_source + delta1 * (1 - torch.from_numpy(mask[0] / 256).cuda()).float())
            )
            mid_feature = loss_network(start_pred_target * torch.from_numpy(mask[0] / 256).cuda().float())
            loss_feature = F.mse_loss(target_feature[2], mid_feature[2])
            loss_l2 = F.mse_loss(start_pred_target * torch.from_numpy(mask[0] / 256).cuda(),
                                 target_source * torch.from_numpy(mask[0] / 256).cuda())
            loss = -1 * (4 * loss_l2 + loss_feature)

            loss.backward()
            grad = -delta1.grad.detach()

            d = delta1
            d = clamp(d + self.step_alpha * torch.sign(grad), -self.epsilon, self.epsilon)
            delta1.data = d
            delta1.grad.zero_()

        adv1 = clamp(img_source + delta1 * (1 - torch.from_numpy(mask[0] / 256).cuda()).float(), self.lower_limit,
                     self.upper_limit)
        adv1_pred, adv1_mask, alpha, w, _ = self.model(adv1)
        return img_logo, adv1, adv1_pred, adv1_mask, mask

    def MMark(self, img_source, logo_path, seed, t, lamda):
        img_logo, mask, rotate_angle, logo_height, logo_width, alpha, start_height, start_width = generate_watermark_small(
            img_source, logo_path, seed)
        img_source = torch.unsqueeze(img_logo.cuda(), 0).type(torch.float32)
        img_source.requires_grad = True

        delta1 = torch.zeros_like(img_source).cuda()
        delta1.requires_grad = True

        seed_num = 0

        for i in range(self.args.attack_iter):
            loss = 0
            start_pred_target, start_mask, start_alpha, start_w, start_I_watermark = self.model((img_source + delta1).float())
            mid_source = img_source.clone().detach().cuda()
            for batch in range(20):
                A = random.randint(1, 1000)
                mid_source, _ = generate_watermark_ori(mid_source, logo_path, A + seed_num)
                mid_source = torch.unsqueeze(mid_source.cuda(), 0)
                mid_pred_target, mid_mask, mid_alpha, mid_w, mid_I_watermark = self.model(mid_source + delta1.cuda().float())
                loss += 10 * torch.sqrt(mse_w_w(mid_pred_target * mask[0], (mid_source + delta1) * mask[0], np.sum(mask[0])) + 1e-8)
                lossg = 1 * torch.sqrt(F.mse_loss((mid_source + delta1), mid_pred_target) + 1e-8)
                loss += lossg
                seed_num += 1
                loss = loss / 20
            
            loss.backward()
            grad = -delta1.grad.detach()

            d = delta1
            d = clamp(d + self.step_alpha * torch.sign(grad), -self.epsilon, self.epsilon)
            delta1.data = d
            delta1.grad.zero_()

        adv1 = clamp(img_source + delta1.cuda().float(), self.lower_limit, self.upper_limit)
        adv1_pred, adv1_mask, alpha, w, _ = self.model(adv1)
        return img_logo, adv1, adv1_pred, adv1_mask, mask
