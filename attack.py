import cv2
import argparse
from collections import namedtuple
import torchvision.models as models
from tqdm import tqdm
import torchvision
import time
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
    argparser.add_argument('--model', type=str, default='WDNet')
    argparser.add_argument('--load_path', type=str, default='./weights/WDNet_G.pkl')
    argparser.add_argument('--image_path', type=str, default='./datasets/CLWD/')
    argparser.add_argument('--train_path', type=str, default='./datasets/CLWD/')
    argparser.add_argument('--logo_path', type=str, default='./datasets/CLWD/')
    argparser.add_argument('--epsilon', type=int, default=8)
    argparser.add_argument('--start_epsilon', type=int, default=8)
    argparser.add_argument('--step_alpha', type=int, default=2)
    argparser.add_argument('--seed', type=int, default=160)
    argparser.add_argument('--num_img', type=int, default=10000)
    argparser.add_argument('--attack_iter', type=int)
    argparser.add_argument('--save_path', type=str, default='./data/adversarial_samples')
    argparser.add_argument('--methods', type=str, nargs='+', 
                           default=['clean', 'dt_mwam'])
    argparser.add_argument('--resume_from', type=int, default=1)
    
    return argparser


def save_image_png(image_tensor, save_path, filename):
    image_output = image_tensor.cpu().detach()
    image_output = (image_output.squeeze(0).permute(1, 2, 0).numpy())
    image_output = np.round(image_output * 255).astype(np.uint8)
    image_output = cv2.cvtColor(image_output, cv2.COLOR_RGB2BGR)
    
    os.makedirs(save_path, exist_ok=True)
    
    full_path = os.path.join(save_path, filename)
    cv2.imwrite(full_path, image_output, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    
    return full_path


def main():
    argparser = main_parser()
    args = argparser.parse_args()

    mean = (0.0, 0.0, 0.0)
    std = (1.0, 1.0, 1.0)
    mu = torch.tensor(mean).view(3, 1, 1).cuda()
    std = torch.tensor(std).view(3, 1, 1).cuda()
    upper_limit = ((1 - mu) / std)
    lower_limit = ((0 - mu) / std)
    epsilon = (args.epsilon / 255.) / std
    start_epsilon = (args.start_epsilon / 255.) / std
    step_alpha = (args.step_alpha / 255.) / std
    np.random.seed(args.seed)

    if args.model == 'WDNet':
        model = generator(3, 3)
        model.eval()
        optimizer = WDNet_WV(model, args, epsilon, start_epsilon, step_alpha, upper_limit, lower_limit)
        model.load_state_dict(torch.load(os.path.join(args.load_path), map_location='cpu'))
        model.cuda()
    elif args.model == 'BVMR':
        _opt = load_globals('./', {}, override=False)
        _device = torch.device('cuda')
        model = init_nets(_opt, './', _device, 11).eval()
        optimizer = BVMR_WV(model, args, epsilon, start_epsilon, step_alpha, upper_limit, lower_limit)
    elif args.model == 'SplitNet':
        model = models.__dict__['vvv4n']().cuda()
        model.load_state_dict(torch.load('./weights/SplitNet.pth.tar')['state_dict'])
        model.eval()
        optimizer = SplitNet_WV(model, args, epsilon, start_epsilon, step_alpha, upper_limit, lower_limit)
    elif args.model == 'DENet':
        parser = DENet_Options().init(argparser)
        model = DE_models.__dict__['slbr'](datasets=(None, None), args=parser.parse_args())
        model.model.eval()
        optimizer = DENet_WV(model, args, epsilon, start_epsilon, step_alpha, upper_limit, lower_limit)
    elif args.model == 'MNet':
        parser = MNet_Options().init(argparser)
        model = M_models.__dict__['basic'](datasets=(None, None), args=parser.parse_args())
        model.model.eval()
        optimizer = MNet_WV(model, args, epsilon, start_epsilon, step_alpha, upper_limit, lower_limit)

    transform_norm = transforms.Compose([transforms.ToTensor()])

    for method in args.methods:
        method_dir = os.path.join(args.save_path, method)
        os.makedirs(method_dir, exist_ok=True)

    stats_file_path = os.path.join(args.save_path, 'generation_stats.txt')
    with open(stats_file_path, 'w') as stats_file:
        for t in tqdm(range(1, args.num_img + 1)):
            logo_index = np.random.randint(1, 161)
            logo_path = os.path.join(args.logo_path, '%s.png' % (logo_index))

            source_path = os.path.join(args.image_path, '%s.jpg' % (t))
            img_source = Image.open(source_path)
            img_source = transform_norm(img_source)
            img_source = torch.unsqueeze(img_source.cuda(), 0)

            seed = np.random.randint(0, 1000)
            lamda = 16

            if t < args.resume_from:
                continue
                
            for method in args.methods:
                try:
                    if method == 'clean':
                        adv_clean, adv_clean_pred, adv_clean_mask, mask = optimizer.Clean(img_source, logo_path, seed)
                        filename = f'{t:05d}.png'
                        save_image_png(adv_clean, os.path.join(args.save_path, method), filename)

                    elif method == 'dt_mwam':
                        img_logo, adv_dt_mwam, adv_dt_mwam_pred, adv_dt_mwam_mask, mask = optimizer.MMark_di_ti(
                            img_source, logo_path, seed, t, lamda)
                        filename = f'{t:05d}.png'
                        save_image_png(adv_dt_mwam, os.path.join(args.save_path, method), filename)

                    elif method == 'dt_iwv':
                        img_logo, adv_dt_iwv, adv_dt_iwv_pred, adv_dt_iwv_mask, mask = optimizer.IWV_di_ti(
                            img_source, logo_path, seed)
                        filename = f'{t:05d}.png'
                        save_image_png(adv_dt_iwv, os.path.join(args.save_path, method), filename)

                    elif method == 'dt_mp' and loss_network is not None:
                        img_logo, adv_dt_mp, adv_dt_mp_pred, adv_dt_mp_mask, mask = optimizer.markpainting_di_ti(
                            img_source, logo_path, seed, t, loss_network)
                        filename = f'{t:05d}.png'
                        save_image_png(adv_dt_mp, os.path.join(args.save_path, method), filename)

                    elif method == 'dt_sim':
                        img_logo, adv_sit_dt, adv_sit_dt_pred, adv_sit_dt_mask, mask = optimizer.SIM_di_ti(
                            img_source, logo_path, seed)
                        filename = f'{t:05d}.png'
                        save_image_png(adv_sit_dt, os.path.join(args.save_path, method), filename)

                    elif method == 'uwv':
                        img_uwv, mask = generate_watermark_ori(img_source, logo_path, seed)
                        adv_img = img_uwv + delta
                        filename = f'{t:05d}.png'
                        save_image_png(adv_img, os.path.join(args.save_path, method), filename)

                    elif method == 'iwv':
                        img_logo, adv_iwv, adv_iwv_pred, adv_iwv_mask, mask = optimizer.IWV(
                            img_source, logo_path, seed)
                        filename = f'{t:05d}.png'
                        save_image_png(adv_iwv, os.path.join(args.save_path, method), filename)

                    elif method == 'mp' and loss_network is not None:
                        img_logo, adv_mp, adv_mp_pred, adv_mp_mask, mask = optimizer.markpainting(
                            img_source, logo_path, seed, t, loss_network)
                        filename = f'{t:05d}.png'
                        save_image_png(adv_mp, os.path.join(args.save_path, method), filename)

                    elif method == 'mwam':
                        img_logo, adv_mwam, adv_mwam_pred, adv_mwam_mask, mask = optimizer.MMark(
                            img_source, logo_path, seed, t, lamda)
                        filename = f'{t:05d}.png'
                        save_image_png(adv_mwam, os.path.join(args.save_path, method), filename)

                    elif method == 'di':
                        img_logo, adv_di, adv_di_pred, adv_di_mask, mask = optimizer.di(
                            img_source, logo_path, seed, t)
                        filename = f'{t:05d}.png'
                        save_image_png(adv_di, os.path.join(args.save_path, method), filename)

                    elif method == 'ti':
                        img_logo, adv_ti, adv_ti_pred, adv_ti_mask, mask = optimizer.ti(
                            img_source, logo_path, seed, t)
                        filename = f'{t:05d}.png'
                        save_image_png(adv_ti, os.path.join(args.save_path, method), filename)

                except Exception as e:
                    print(f"...")
                    stats_file.write(f"...")
                    continue

            if t % 100 == 0:
                progress_msg = f"..."
                print(progress_msg)
                stats_file.write(f"{progress_msg}\n")
                stats_file.flush()

        completion_msg = f"..."
        print(completion_msg)
        stats_file.write(f"\n{completion_msg}\n")
        
        print("...")
        stats_file.write("...")


if __name__ == '__main__':
    main()