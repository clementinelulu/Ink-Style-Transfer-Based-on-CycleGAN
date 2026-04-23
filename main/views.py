# 所有导入放在文件顶部
import os
import sys
import uuid
import torch
from PIL import Image
from torchvision import transforms
from django.shortcuts import render
from django.http import JsonResponse
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt
# -------------------------- 核心修改：相对路径配置 --------------------------
# 获取当前文件（views.py）的绝对路径
CURRENT_FILE = os.path.abspath(__file__)
# 获取 main 文件夹路径（views.py 所在目录）
MAIN_DIR = os.path.dirname(CURRENT_FILE)
# 获取项目根目录（main 文件夹的上一级，即 pic2ink/）
PROJECT_ROOT = os.path.dirname(MAIN_DIR)

# 配置 CycleGAN 路径
CYCLEGAN_ROOT = os.path.join(PROJECT_ROOT, 'cycleGan')
sys.path.append(CYCLEGAN_ROOT)
from models.cycle_gan_model import CycleGANModel
from options.test_options import TestOptions

# 全局初始化模型
# 全局初始化模型（彻底绕过命令行参数）
def init_model():
    # 1. 先创建一个空的 opt 对象（不用 TestOptions().parse()）
    class Opt:
        pass
    opt = Opt()

    # 2. 手动设置所有 CycleGAN 必需的参数（按你的训练配置填）
    opt.dataroot = os.path.join(PROJECT_ROOT, 'static', 'uploads')  # 上传文件夹相对路径
    opt.name = 'lucytest'  # 你的实验名
    opt.epoch = 'latest'   # 加载最新模型
    opt.checkpoints_dir = os.path.join(PROJECT_ROOT, 'cycleGan', 'checkpoints')  # 权重文件夹相对路径
    opt.model = 'cycle_gan'
    opt.input_nc = 3       # 输入通道数（RGB图填3）
    opt.output_nc = 3      # 输出通道数
    opt.ngf = 64           # 生成器特征数（训练时用多少就填多少）
    opt.ndf = 64           # 判别器特征数
    opt.netD = 'basic'
    opt.netG = 'resnet_9blocks'  # 训练时用的生成器结构
    opt.n_layers_D = 3
    opt.norm = 'instance'  # 归一化方式（训练时用的instance/batch）
    opt.init_type = 'normal'
    opt.init_gain = 0.02
    opt.no_dropout = True
    opt.dataset_mode = 'single'
    opt.direction = 'AtoB'
    opt.serial_batches = True
    opt.num_threads = 0    # 必须设为0，否则Django会卡死
    opt.batch_size = 1
    opt.load_size = 512
    opt.crop_size = 512
    opt.max_dataset_size = float("inf")
    opt.preprocess = 'resize'
    opt.no_flip = True
    opt.display_winsize = 256
    opt.load_iter = 0
    opt.verbose = False
    opt.suffix = ''
    opt.use_wandb = False
    opt.wandb_project_name = 'CycleGAN-and-pix2pix'
    opt.results_dir = 'results/'
    opt.aspect_ratio = 1.0
    opt.phase = 'test'
    opt.eval = True
    opt.num_test = 50
    opt.gpu_ids = [0] if torch.cuda.is_available() else []  # GPU/CPU

    # 👇 新增关键属性（解决 AttributeError）
    opt.isTrain = False  # 测试模式必须设为 False
    opt.display_id = -1  # 禁用可视化（Django里用不到）
    opt.display_freq = 0  # 禁用显示频率
    opt.print_freq = 0  # 禁用打印频率

    # 强制使用第0块GPU（确认有GPU时用）
    opt.device = torch.device('cuda:0')

    # 3. 导入CycleGANModel并初始化
    from models.cycle_gan_model import CycleGANModel
    model = CycleGANModel(opt)
    model.setup(opt)  # 加载训练好的权重
    model.eval()      # 设为评估模式
    return model

model = init_model()

# 图片预处理
def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    return transform(img).unsqueeze(0)

# 生成水墨图
def generate_ink_image(input_tensor):
    # 优化点2：加模型是否加载成功的判断
    if model is None:
        raise ValueError("模型未加载成功，无法生成水墨图")

    with torch.no_grad():
        # 关键修改：补全 B 张量（空张量，形状和 A 一致）
        # input_tensor 形状是 [1,3,512,512]，所以 B 也建一个同样形状的空张量
        empty_B = torch.zeros_like(input_tensor).to(model.device)
        # 传入 A 和 B，避免 KeyError
        model.set_input({'A': input_tensor, 'B': empty_B, 'A_paths': '', 'B_paths': ''})
        model.forward()
        fake_B = model.fake_B.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        fake_B = (fake_B + 1) / 2.0 * 255.0
        return Image.fromarray(fake_B.astype('uint8'))

# 上传和转换接口
@csrf_exempt
def upload_and_convert(request):
    if request.method == 'POST' and request.FILES.get('image'):
        img_file = request.FILES['image']
        img_name = f"{uuid.uuid4().hex}_{img_file.name}"
        upload_path = os.path.join(settings.MEDIA_ROOT, img_name)
        with open(upload_path, 'wb+') as f:
            for chunk in img_file.chunks():
                f.write(chunk)

        input_tensor = preprocess_image(upload_path)
        result_img = generate_ink_image(input_tensor)

        result_name = f"result_{img_name}"
        result_path = os.path.join(settings.RESULT_ROOT, result_name)
        result_img.save(result_path)

        return JsonResponse({
            'success': True,
            'original': f"/static/uploads/{img_name}",
            'result': f"/static/results/{result_name}"
        })
    return JsonResponse({'success': False, 'error': '上传失败'})

# 首页视图
def index(request):
    return render(request, 'index.html')