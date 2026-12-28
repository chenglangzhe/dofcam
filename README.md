# 景深相机

在手机浏览器里运行的景深（背景虚化）相机。拍照或从相册选一张照片，AI 在本机判断画面远近，点哪里哪里清楚，再像单反一样调光圈（f/1.0–f/16）、选光斑形状。

- 照片只在本机处理，不会上传。
- 首次打开会下载约 38 MB 的模型和运行库，之后离线可用。
- iPhone：用 Safari 打开，点分享按钮 →「添加到主屏幕」。

## 第三方组件

- **Depth Anything V2 Small**（`model/depth.onnx`，ONNX 量化版来自 onnx-community/depth-anything-v2-small）— Apache License 2.0，© Depth Anything V2 作者。https://github.com/DepthAnything/Depth-Anything-V2
- **ONNX Runtime Web 1.22.0**（`ort/`）— MIT License，© Microsoft Corporation。https://github.com/microsoft/onnxruntime
