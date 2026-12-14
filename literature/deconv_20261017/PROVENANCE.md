# DEConv备用结构来源与接入选择

Zixuan Chen, Zewei He, Zhe-Ming Lu. DEA-Net: Single Image Dehazing Based on Detail-Enhanced Convolution and Content-Guided Attention. IEEE Transactions on Image Processing 33 (2024), 1002–1015. DOI:10.1109/TIP.2024.3354108，PMID:38252568。

- 原始元数据：https://pubmed.ncbi.nlm.nih.gov/38252568/
- 作者仓库：https://github.com/cecret3350/DEA-Net
- 固定提交：599d4d5533325aec0ceca81e661f3eeb2b0619e8。
- 核对文件：code/model/modules/deconv.py，以及deablock_train.py。
- 作者仓库API未返回许可证；不声称其为MIT/Apache。此处独立实现公开差分核的数学操作，不复制整仓或执行作者硬编码CUDA类。发布前核对代码授权。

作者DEConv包括普通、中心差分、角度差分、水平差分、垂直差分五种核；径向差分Conv2d_rd虽然定义于原文件，但作者DEConv.forward没有采用，因此本实现也不加入。水平/垂直分支由长度3的1D核展开为3×3，其余为3×3。五核与偏置求和，实际前向只执行一次卷积。角度索引为[3,0,1,6,4,2,7,8,5]，theta=1。中心核中心点减去整个核的和；不将其错误解释为直接锐化原图。

备用集成：保留当前A/P2/LSK0.01/C2微调，在64通道P2细节编码之后加入detail+ReLU(DEConv(detail))，再执行原LSK残差与投影。该残差沿用作者DEBlockTrain的第一段，但不是整个DEA-Net/DEAB/CGA。没有图像重建、去雾损失、HBS或CPD叠加；原检测与A损失不变。差分卷积可能放大噪声，能否在FOD退化下获益未知。

五分支训练参数135,488，导出后可合并为64→64单个3×3含bias卷积的36,928参数，但相对原无该层的检测器仍增加一层运算，不能说零额外推理开销。折叠在同一GPU以相同FP32运算生成核，导出前核对真实图预测。若正向，可补单个普通3×3残差卷积对照，其初始化复制DEConv有效核，以区分普通增加一层卷积和差分参数化的贡献。

当前文件仅固定候选结构，不预填性能。每次训练仍480/batch4、同一父模型、独立800更新；不能把输入放大或续训算成该模块提升。
