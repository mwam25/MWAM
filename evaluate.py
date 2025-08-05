import cv2
import argparse
import os
import numpy as np
from tqdm import tqdm
import torchvision.models as models
from PIL import Image
from generate_wm import generate_watermark_ori
import model.DENet.src.models as DE_models
import model.MNet.scripts.machines as M_models
from model.DENet.options import Options as DENet_Options
from model.MNet.options import Options as MNet_Options
from utils import *
from model.WDNet import *
from model.BVMR import *
from model.SplitNet import *
from model.DENet import *
from model.MNet import *
from psnr_and_ssim import psnrloss, rmse, mse, mse_w_w
import pytorch_ssim_change as pytorch_ssim


os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'


def main_parser():
    argparser = argparse.ArgumentParser(description="")
    argparser.add_argument('--model', type=str, default='SplitNet')
    argparser.add_argument('--load_path', type=str, default='./weights/WDNet_G.pkl')
    argparser.add_argument('--adversarial_path', type=str, default='./data/adversarial_samples')
    argparser.add_argument('--methods', type=str, nargs='+', default=['clean', 'mwam'])
    argparser.add_argument('--save_path', type=str, default='./data/blackbox_results')
    argparser.add_argument('--num_img', type=int, default=10000)
    argparser.add_argument('--save_images', action='store_true')
    argparser.add_argument('--logo_path', type=str, default='./datasets/CLWD')
    argparser.add_argument('--seed', type=int, default=160)
    
    return argparser


def load_png_image(image_path):
    if not os.path.exists(image_path):
        return None
    
    img = Image.open(image_path).convert('RGB')
    transform_norm = transforms.Compose([transforms.ToTensor()])
    img_tensor = transform_norm(img)
    return torch.unsqueeze(img_tensor.cuda(), 0)


def save_result_image(image_tensor, save_path, filename):
    image_output = image_tensor.cpu().detach()
    image_output = (image_output.squeeze(0).permute(1, 2, 0).numpy()) * 255.0
    image_output = np.clip(image_output, 0, 255).astype(np.uint8)
    image_output = cv2.cvtColor(image_output, cv2.COLOR_RGB2BGR)
    
    os.makedirs(save_path, exist_ok=True)
    full_path = os.path.join(save_path, filename)
    cv2.imwrite(full_path, image_output)
    
    return full_path


def main():
    argparser = main_parser()
    args = argparser.parse_args()

    mean = (0.0, 0.0, 0.0)
    std = (1.0, 1.0, 1.0)
    mu = torch.tensor(mean).view(3, 1, 1).cuda()
    std_tensor = torch.tensor(std).view(3, 1, 1).cuda()
    upper_limit = ((1 - mu) / std_tensor)
    lower_limit = ((0 - mu) / std_tensor)
    
    epsilon = (8 / 255.) / std_tensor
    start_epsilon = (8 / 255.) / std_tensor
    step_alpha = (2 / 255.) / std_tensor
    
    np.random.seed(args.seed)
    
    if args.black_model == 'WDNet':
        model = generator(3, 3)
        model.eval()
        optimizer = WDNet_WV(model, args, epsilon, start_epsilon, step_alpha, upper_limit, lower_limit)
        model.load_state_dict(torch.load(args.load_path, map_location='cpu'))
        model.cuda()
    elif args.black_model == 'BVMR':
        _opt = load_globals('./', {}, override=False)
        _device = torch.device('cuda')
        model = init_nets(_opt, './', _device, 11).eval()
        optimizer = BVMR_WV(model, args, epsilon, start_epsilon, step_alpha, upper_limit, lower_limit)
    elif args.black_model == 'SplitNet':
        model = models.__dict__['vvv4n']().cuda()
        model.load_state_dict(torch.load('./weights/SplitNet.pth.tar')['state_dict'])
        model.eval()
        optimizer = SplitNet_WV(model, args, epsilon, start_epsilon, step_alpha, upper_limit, lower_limit)
    elif args.black_model == 'DENet':
        parser = DENet_Options().init(argparser)
        model = DE_models.__dict__['slbr'](datasets=(None, None), args=parser.parse_args())
        model.model.eval()
        optimizer = DENet_WV(model, args, epsilon, start_epsilon, step_alpha, upper_limit, lower_limit)
    elif args.black_model == 'MNet':
        parser = MNet_Options().init(argparser)
        model = M_models.__dict__['basic'](datasets=(None, None), args=parser.parse_args())
        model.model.eval()
        optimizer = MNet_WV(model, args, epsilon, start_epsilon, step_alpha, upper_limit, lower_limit)

    metrics = ['psnr', 'ssim', 'mse', 'rmse', 'rmse_w_w']
    total_metrics = {}
    valid_counts = {}
    all_results = {}
    for method in args.methods:
        total_metrics[method] = {}
        all_results[method] = []

    result_file_path = os.path.join(args.save_path, f'results_{args.model}.txt')
    with open(result_file_path, 'w') as result_file:
        for method in args.methods:
            method_dir = os.path.join(args.adversarial_path, method)
            if args.save_images:
                save_dir = os.path.join(args.save_path, f'{method}_{args.black_model}')
            
            for t in tqdm(range(1, args.num_img + 1), desc=f"..."):
                png_path = os.path.join(method_dir, f'{t:05d}.png')
                adv_img = load_png_image(png_path)
                
                try:
                    logo_index = np.random.randint(1, 161)
                    logo_path = os.path.join(args.logo_path, '%s.png' % (logo_index))
                    seed = np.random.randint(0, 1000)
                    
                    dimen = 80 * 3
                    fit_fun = Fitness(args, optimizer, dimen, adv_img, seed, logo_path)
                    
                    with torch.no_grad():
                        processed_img, watermark_img = optimizer.Clean_with_img(adv_img)
                    
                    psnr, ssim_val, mse_val, rmse_val, rmse_w_w = fit_fun.get_index(adv_img, processed_img)
                    
                    total_metrics[method]['psnr'] += psnr
                    total_metrics[method]['ssim'] += ssim_val
                    total_metrics[method]['mse'] += mse_val
                    total_metrics[method]['rmse'] += rmse_val
                    total_metrics[method]['rmse_w_w'] += rmse_w_w
                    valid_counts[method] += 1
                    
                    all_results[method].append((t, rmse_w_w, psnr, ssim_val, mse_val, rmse_val))
                    
                    if args.save_images:
                        save_result_image(processed_img, save_dir, f'{t:05d}_processed.jpg')
                        
                except Exception as e:
                    print(f"...")
                    result_file.write(f"...")
                    continue
                
                if valid_counts[method] > 0 and valid_counts[method] % 100 == 0:
                    current_avg = {}
                    for metric in metrics:
                        current_avg[metric] = total_metrics[method][metric] / valid_counts[method]
                    
                    progress_msg = f"..."
                    print(progress_msg)
                    result_file.write(f"{progress_msg}\n")
                    result_file.flush()
            
            if valid_counts[method] > 0:
                avg_metrics = {}
                for metric in metrics:
                    avg_metrics[metric] = total_metrics[method][metric] / valid_counts[method]
                
                method_result = f"..."
                print(method_result)
                result_file.write(method_result + "\n")
            
            else:
                no_valid_msg = f"..."
                print(no_valid_msg)
                result_file.write(no_valid_msg + "\n")


if __name__ == '__main__':
    import time
    main()