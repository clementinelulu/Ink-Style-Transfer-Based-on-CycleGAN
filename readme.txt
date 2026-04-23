CycleGAN水墨转换系统

环境要求
Python: 3.11，Pycharm Community
操作系统: Windows
GPU: NVIDIA GPU
CUDA: 11.8

依赖库bash
pip install django==4.2.0
pip install pillow==9.5.0
pip install numpy==1.24.3

# PyTorch
# GPU（CUDA 11.8）：
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

操作说明
打开pycharm，配制好python解释器、安装好相应的依赖库后，在终端输入：
python manage.py runserver
点击访问：http://localhost:8000即可看到项目网页