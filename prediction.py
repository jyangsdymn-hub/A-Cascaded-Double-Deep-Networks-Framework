import torch
import numpy as np
import glob
import os

# 1. 设置模型参数（与你训练时一致！）
class Args:
    n_resblocks = 16    # 你的模型训练时用的
    n_feats = 64        # 你的模型训练时用的
    n_colors = 1        # 灰度地震数据一般为1
    res_scale = 1.0     # 默认即可
    scale = [2]         # 超分倍数，与你的实验一致

args = Args()

# 2. 导入EDSR模型
from model.edsr import EDSR

# 3. 实例化模型并加载权重
model_path = '/root/15_SeismicSuperResolution-master/experiment/edsr_baseline_x2/model/model_best.pt'  # 权重路径
model = EDSR(args)
state = torch.load(model_path, map_location='cpu')
model.load_state_dict(state, strict=True)
model.eval()

# 4. 数据目录与保存目录
data_dir = '/root/15_SeismicSuperResolution-master/Lu_cut/'
save_dir = '/root/15_SeismicSuperResolution-master/experiment/edsr_baseline_x2/manual-results_Lu/'
os.makedirs(save_dir, exist_ok=True)

# 5. 推理每个dat文件
for dat_file in glob.glob(os.path.join(data_dir, '*.dat')):
    fname = os.path.basename(dat_file)
    # 假设文件名如 xxx_608x400.dat，自动解析shape
    try:
        shape_str = fname.split('_')[-1].replace('.dat','')
        h, w = map(int, shape_str.split('x'))
    except Exception as e:
        print(f"解析shape失败: {fname}, 跳过。原因: {e}")
        continue

    arr = np.fromfile(dat_file, dtype=np.float32).reshape((h, w))
    # 归一化
    mi, ma = arr.min(), arr.max()
    arr_norm = (arr - mi) / (ma - mi + 1e-8)
    inp = torch.from_numpy(arr_norm).unsqueeze(0).unsqueeze(0).float()  # shape: [1,1,H,W]

    with torch.no_grad():
        sr = model(inp)
    sr_np = sr.squeeze().cpu().numpy()

    # 反归一化
    sr_np = sr_np * (ma - mi) + mi

    # 保存：文件名加_SR
    out_path = os.path.join(save_dir, fname.replace('.dat', '_SR.dat'))
    sr_np.astype(np.float32).tofile(out_path)
    print(f'Saved: {out_path}')

print("所有数据推理完成！")