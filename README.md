## 可训练任务（本机 2-core CPU）

### CNN 分类（CIFAR-10）
- `train_cifar_cnn.py`：小型 CNN（Conv2d→Conv2d→Linear），8 轮约 50 分钟
- 验证准确率约 0.63（CIFAR-10 很难，只能做到这么多）

### MLP 回归（MNIST）
- `train_mlp_regression.py`：3 层 MLP（784→64→1），输入图像、目标为数字 0–9
- 5 轮约 5 分钟，验证 RMSE ≈ 1.33

### 序列分类（合成 LSTM）
- `train_seq_classifier.py`：LSTM（input=1, hidden=16, 3 类），合成序列数据
- 20 轮约 9 秒，验证准确率 ≈ 0.33（接近 3 类随机猜测）

### PCA 降维（CIFAR-10）
- `pca_demo.py`：对 CIFAR-10 5000 张图做 PCA，16 个主成分
- 前 10 项解释方差：0.2919, 0.1125, 0.0664, 0.0371, 0.0354, 0.0288, 0.0265, 0.0219, 0.0211, 0.0145
