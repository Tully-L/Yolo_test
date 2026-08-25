# Yolo_test

基于 Ultralytics YOLO11（OBB 旋转框检测）的 X 光违禁品检测项目。仓库内置完整的 `ultralytics-main` 源码，并在其基础上做了定制：新增 `yoloxray` 模型结构（在 YOLO11 OBB 头部加入 `GlobalContext` 模块），配套 `OPIXray` 数据集配置（folding、straight、scissor、utility、multi-tool 等刀具类别），用于安检 X 光图像中的违禁品识别。项目提供 `UI.py` 桌面客户端（PyQt5 + OpenCV），支持加载 `.pt` 模型、对图片/视频进行检测并保存标注结果。

## 截图

![](https://raw.githubusercontent.com/Tully-L/Yolo_test/master/ultralytics-main/ultralytics/images/xray_hard02907.png)
