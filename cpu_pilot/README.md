# CPU 对照试验

本次试验使用 Oxford-IIIT Pet 原始图像与 trimap 的可用子集。训练、反馈、验证和独立测试样本数分别为 80、18、18 和 49。样本来自公开镜像并沿用官方训练、测试划分清单。像素级边界标注在训练和指标计算中均排除。[原始数据说明](https://robots.ox.ac.uk/~vgg/data/pets/) · [本次获取数据所用镜像](https://huggingface.co/datasets/yimingshi/ViT-FineTune/tree/1cc46adc2014ae0f8d67cc55a84d2022886b0364/oxford-iiit-pet)

`sample.npz` 保存本次使用的 96×96 图像、标签和固定样本名单。`results.json` 保存实测的逐轮反馈、候选配置、决策、算时及测试集累计 TP、FP、FN 计数。

使用 PyTorch 2.14.0+cpu、torchvision 0.29.0+cpu、NumPy、OpenCV 和 Pillow 可在本机复跑。复跑结果另存以保留论文所用的原始日志。请在合并后的项目根目录（segmentation_models.pytorch）运行以下命令。

```powershell
python .\cpu_pilot\run.py --prepared .\cpu_pilot\sample.npz --output .\cpu_pilot\rerun.json
```
