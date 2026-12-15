# Data credits and changes

See reports/sources.csv for all 13 Roboflow projects reviewed, original URLs, versions and the SHA-256 digest of each of ten exported ZIPs. Six exports did not enter training or evaluation. Three projects were reviewed through their metadata. The selected Roboflow projects list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images and raw YOLO labels are excluded.

- [COCBaseDetection, COC Layout Detection v3](https://universe.roboflow.com/cocbasedetection/coc_layout_detection/dataset/3) supplied the 47-label English base. See notices/ATTRIBUTION.txt and notices/original47.csv for the translation.
- [lolo, coc defence detection v8](https://universe.roboflow.com/lolo-nsnoz/coc-defence-detection-thmmp/dataset/8) provided 105 images. We standardized names, resized frames and mirrored training examples.
- [Gyokhans Workspace, clash-of-scouts-defenses v4](https://universe.roboflow.com/gyokhans-workspace/clash-of-scouts-defenses/dataset/4) provided additional defenses and banner labels. We grouped labeled examples and mapped direction and mode variants into English building families.
- [clash of clans 1, COC item detector v18](https://universe.roboflow.com/clash-of-clans-1/coc-item-detector/dataset/18) provided 536 screenshots. We selected bottom-row annotations, cropped strips and trained a separate portrait and center reader.
- [mehedi, clash 4 v1](https://universe.roboflow.com/mehedi/clash-4/dataset/1) supplied 42 external evaluation frames. We excluded hero altars, aligned equivalent names and resized frames.

See notices/Layout47.md, notices/V4_1.md and notices/V4-source-history.md for inherited model provenance, reference sources, private capture scope and the three Hugging Face datasets. Their references to files and directories describe the earlier kits. The level classifier is inherited unchanged from V4.1. Original game images remain the property of their owners. There is no affiliation with the game creators or data contributors. Review the Ultralytics and dataset notices, including the conflicting Pranjal notices, before public distribution.
