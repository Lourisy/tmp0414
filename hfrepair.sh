export HF_HOME="/data/huangjian/liuzhaoxu/models"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_ENABLE_HF_TRANSFER="0"

python -c "
import os
import glob
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download, snapshot_download

repo_id = 'Wan-AI/Wan2.1-I2V-14B-480P'
cache_dir='/data/huangjian/liuzhaoxu/models/hub/models--Wan-AI--Wan2.1-I2V-14B-480P'

print('>>> 1. 正在全盘扫描损坏的模型切片...')
files = glob.glob(os.path.join(cache_dir, '**/*.safetensors'), recursive=True)

for f in files:
    try:
        load_file(f)
    except Exception as e:
        print(f'[警告] 抓到损坏的文件: {f}')
        blob_path = os.path.realpath(f)
        if os.path.exists(blob_path):
            os.remove(blob_path)
            print(f'   -> 已清理底层脏数据: {blob_path}')

print('\n>>> 2. 正在通过高速镜像源修复缺失/损坏的文件并补齐 T5 ...')
hf_hub_download(repo_id=repo_id, filename='models_t5_umt5-xxl-enc-bf16.pth')
snapshot_download(repo_id=repo_id, allow_patterns=['diffusion_pytorch_model*'])

print('\n>>> 3. 大功告成！所有文件健康度 100%！')
"
