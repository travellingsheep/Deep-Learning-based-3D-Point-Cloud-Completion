# 点云补全交互对照

三栏依次显示 Input、可切换模型的 Prediction、GT。拖动任意一栏同步旋转，滚轮同步缩放，右键拖动同步平移；可调节点大小并重置视角。

## 启动

在当前工作区根目录、已激活的 `pointr` 环境中运行：

```powershell
python pointcloud-viewer/serve.py
```

打开 <http://127.0.0.1:8765>。终端按 `Ctrl+C` 停止。端口被占用时可加 `--port 8766`，然后打开对应地址。请通过 HTTP 服务打开，不能直接双击 HTML。

已生成的 `static/` 包含本地 Plotly 脚本及点云，不依赖 CDN、GPU 或运行时推理；也可将整个 `pointcloud-viewer/` 目录复制到其他电脑运行。

## 数据约定

- PCN 测试集 8 类，每类 150 个候选。按基线 PCN 的 CD-L1 升序排列，从每类前 50 名（飞机放宽到前 80 名）中按 GT 轮廓选 3 个，共 24 个，扫描视角均为 `00`。并列时按物体 ID、视角 ID 排序。编号表示 PCN 类内排名，具体选择见 `build_data.py` 的 `RANKS`。
- 模型包括 PCN、PCN_no_bn、PCN_bn、FoldingNet、OriginalFoldingNet、PoinTr、AdaPoinTr。选择后固定输入和 GT，仅替换中间输出；默认显示 PCN。
- 导出前逐点核对七组缓存的 `input`、`gt`、`input_sample_indices`、`input_valid_mask` 完全相同。输入只显示 mask 内的有效点；预测和 GT 各保留全部 16,384 点，不降采样。
- 点坐标保持原值，以小端 float32 的连续 XYZ 存入 `.bin`。每个样本的坐标范围覆盖输入、GT、七组预测；三栏坐标尺度一致，切换模型也不改变尺度。颜色按相同 Y 坐标范围映射。
- 旋转仅改变观察相机，不修改送入模型的点云，不触发推理。切换模型保留当前视角。
- 页面的 CD-L1 ×1000、F-score、Precision、Recall 来自原有测试 CSV，不重新计算；F-score、Precision、Recall 的距离阈值为 0.01。此处沿用原评估口径。

## 文件

- `serve.py`：只监听 `127.0.0.1` 的本地静态服务。
- `build_data.py`：从现有七模型公共评分表选择样本、检查共享输入并导出点云。
- `static/index.html`、`style.css`、`app.js`：页面、样式和三维交互。
- `static/data/manifest.json`：选样身份、指标、点数、共享坐标范围、原始 NPZ 路径及 SHA-256。
- `static/data/<sample_id>/`：每例的输入、GT 和七份预测，共 9 个二进制文件。
- `static/vendor/plotly.min.js`：从现有 `pointr` 环境导出的 Plotly 脚本。

仅在需要重新生成数据时运行：

```powershell
python pointcloud-viewer/build_data.py
```

该命令使用现有 `numpy`、`plotly`，覆盖本目录内生成的数据和 Plotly 脚本；源数据来自同级 `Deep-Learning-based-3D-Point-Cloud-Completion/` 及评分表所记录的工作区内实验路径。

## 验证记录

- `tmp/verify_pointcloud_viewer.py`：已核对 24 个样本的 PCN 分类前 50 名（飞机放宽到前 80 名） CD-L1 选样，216 份导出点云与原始 NPZ 逐点一致，七组共享输入和 GT 一致，指标与评分表一致，坐标范围涵盖全部点；221 个 HTTP 资源均可读取。
- `tmp/verify_pointcloud_viewer_ui.cjs`：在模拟 DOM 和 Plotly 事件环境中执行真实 `app.js`，覆盖 168 种样本／模型组合，检查 XYZ 解析、指标、三个方向的相机同步、拖拽不请求数据、切换模型保留视角、同步过程中的重置和点大小。
- Python 和 JavaScript 语法检查通过。浏览器自动化启动被工具权限拒绝，尚未实测实际 WebGL 成图、鼠标拖拽和滚轮效果。

从工作区根目录复核：

```powershell
python tmp/verify_pointcloud_viewer.py
node tmp/verify_pointcloud_viewer_ui.cjs
```

第一项需要本地服务正在运行。第二项仅用于开发验证，需要已有 Node.js，不是网页运行依赖。
