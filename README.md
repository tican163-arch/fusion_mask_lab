# fusion_mask_lab

Android Compose sandbox for comparing background-removal and mask-fusion pipelines.

## Models

Background masks:

- ModNet FP16
- ModNet INT8
- U2Net-P
- U2Net INT8

Core masks:

- IS-Net
- YOLOv8n-Seg
- ML Kit Subject Segmentation

## Build

```powershell
.\gradlew.bat :app:assembleDebug
```
