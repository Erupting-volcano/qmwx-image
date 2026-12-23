# 三维重建与尺度校准

状态：已接通（2026-12-13 实机验证）。代码在 `feat/reconstruction-p0` 分支。

流程：按视角上传照片 → 建立物体档案 → 提交重建任务 → 后台轮询 → 几何产物落档 → 人工实测尺寸校准 → 尺寸报告 / STL。

## 页面

- 照片按 8 个视角槽位上传：正面（必填）、背面、左、右、顶、底、左前 45°、右前 45°。每个视角一张。
- 提交顺序固定为 `front → back → left → right → top → left_front → right_front → bottom`，档案里的图片顺序即视角标签。
- 重建完成后页面给出：下载网格（OBJ）、下载 STL、测量报告、三条边与「长/宽/厚」的对应关系、校准表单。
- 页面顶部列出已有物体（`GET /api/v1/objects`），可重新载入任一档案。
- 视频上传入口已从页面移除；接口仍接受 `video` 字段，会按 1.5 fps 抽帧，但抽帧视角不可控，不建议用于多视图。

## 后端

| 后端 | 说明 |
|---|---|
| `colmap` | 本机 COLMAP 稀疏重建，只产点云与相机参数，需 `DIGITIZER_COLMAP_BINARY`。当前素材（25 张照片）实测未出模型。 |
| `hunyuan` | 腾讯混元 3D 专业版（`SubmitHunyuanTo3DProJob`），异步生成网格。需要 `.env.hunyuan` 或环境变量里的子账号密钥。 |

混元默认参数：`Model=3.1`、`GenerateType=Normal`、不传 `FaceCount`（服务默认 50 万面，20 积分 ≈ 2 元）、PBR 关闭。显式传 `FaceCount` 会多收 10 积分且面数更少（实测），所以只有非默认面数才传。

- 上传前把每张照片缩到最长边 1600 px 并压缩（接口要求编码后 ≤ 6 MB，手机原图 7 张约 22 MB 会被拒）。
- 多视图最多 4 张（`front` 走 `ImageBase64`，其余走 `MultiViewImages`，支持 `back/left/right/top/bottom/left_front/right_front`）。
- 图片多于 4 张时按「清晰度 + 差异度」挑出 `hunyuan_pick_views` 张（默认 4），并在结果 warnings 里说明。

## 校准

`POST /api/v1/objects/{object_id}/geometry/calibration`

```json
{"length_mm": 65.0, "width_mm": 14.0, "thickness_mm": 8.0, "note": "卡尺"}
```

- 三者都按模型包围盒从长到短排序后匹配；只填长度时其他两种可省略。
- 三个方向各自推算的比例相差超过 35% 时拒绝（可能是量错了边，也可能是模型形状失真）。
- 通过后把 OBJ 顶点乘以比例重写为毫米网格（新产物文件），档案写入 `scale_status="calibrated"`、`scale_mm_per_unit`、`scale_reference`。
- 校准只改尺度，不修形状。实测混元单图形状中厚度约为真实的 2 倍，量出的厚度不可信。
- 没有参照物时单目照片无法自动得出真实尺寸，至少由用户输入一条实测长度。

## 输出接口

| 接口 | 说明 |
|---|---|
| `GET /api/v1/objects` | 所有物体（id、名称、图片数、模型状态、尺度状态、面数、缩略图） |
| `GET /api/v1/objects/{id}` | 档案（`ObjectProfile` JSON） |
| `GET /api/v1/objects/{id}/profile.json` | 同上，作为下载 |
| `POST /api/v1/objects/{id}/reconstructions` | 提交 `{backend?, asset_ids?, use_masks?}` |
| `GET /api/v1/reconstructions/{job_id}` | 状态、阶段、进度、错误信息 |
| `POST /api/v1/reconstructions/{job_id}/cancel` | 取消 |
| `GET /api/v1/objects/{id}/geometry/{kind}` | `mesh` 或 `point_cloud` |
| `GET /api/v1/objects/{id}/geometry/stl` | 从 OBJ 按需转换的二进制 STL |
| `GET /api/v1/objects/{id}/geometry/report` | 顶点数、面数、包围盒、单位、比例、毫米尺寸 |
| `GET /api/v1/objects/{id}/geometry/dimensions` | 三条边的长度与 `长/宽/厚 → X/Y/Z` 映射 |
| `GET /api/v1/objects/{id}/images/{asset_id}/original` | 原图 |
| `GET /api/v1/objects/{id}/images/{asset_id}/mask` | 掩码 |

档案里 `geometry` 持久化 `mesh_path`、`mesh_vertices`、`mesh_faces`、`scale_status`、`scale_mm_per_unit`、`scale_reference`、`quality_notes`。校准后的网格已是毫米，报告里的 `dimensions_mm` 直接读网格，不再乘一次比例。

## 配置

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `DIGITIZER_RECONSTRUCTION_ENABLED` | false | 开启重建 |
| `DIGITIZER_COLMAP_BINARY` | `colmap` | COLMAP 可执行文件 |
| `DIGITIZER_RECONSTRUCTION_TIMEOUT_SECONDS` | 900 | 任务超时 |
| `DIGITIZER_HUNYUAN_SECRET_ID` / `_SECRET_KEY` | — | 未设时读 `.env.hunyuan`（gitignore）再读 `deploy/hunyuan.credentials.json`（占位，提交时为空） |
| `DIGITIZER_HUNYUAN_REGION` | ap-guangzhou | |
| `DIGITIZER_HUNYUAN_VERSION` | 3.1 | |
| `DIGITIZER_HUNYUAN_FACE_COUNT` | 500000 | 非默认值才会传给接口 |
| `DIGITIZER_HUNYUAN_ENABLE_PBR` | false | 开启 +10 积分 |
| `DIGITIZER_HUNYUAN_MAX_VIEWS` | 7 | 接口最多 7 个带标签视角 |
| `DIGITIZER_HUNYUAN_PICK_VIEWS` | 4 | 多于 4 张图时挑几张（1–4） |

## 已知限制

- 生成的形状有偏差（实测厚度约 ×2）；真实四视图下的多视图收益尚未验证。
- 无自动尺度（不识别照片里的尺子/标尺）。
- 无本地稠密重建；无 CAD 导出；无打印前检查（非流形、壁厚）。
- 视角标签依赖提交顺序，尚未写入档案。
- 没有删除、搜索、版本历史、多用户。

## 记录

- 阶段进度说明：`docs/reports/进度说明_20261213.docx`
- 一次 7 视角成功任务：`d065cab0…`（hunyuan，7 张，22:39:10 → 22:42:22，succeeded，500,000 面）
- 测试：`python -m pytest`（本分支 775 passed, 1 skipped）
