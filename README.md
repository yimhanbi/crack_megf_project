# crack_megf_project

저조도, 그림자, 젖은 표면 등 촬영 환경이 달라져도 구조물의 균열을 픽셀 단위로 찾는 석사 연구 프로젝트입니다. 제안 모델 **MEG-Mamba**는 입력 영상에서 환경 단서를 추정해 균열 특징을 보정할 위치와 강도를 조절합니다.

학습과 모델 선택에 사용하지 않은 4개 데이터셋에서 **제로샷 평균 IoU 36.76%**를 기록했습니다.

## 석사학위 논문

[Environmental Robustness and Multi-Cue Adaptive Fusion for Structural Crack Segmentation (PDF)](./thesis.pdf)

임한비(Hanbi Yim) · 한양대학교 대학원

## 기술 스택

- **언어 및 프레임워크** · Python, PyTorch
- **모델** · Mamba 기반 Visual State Space, MEG-Mamba
- **실험 환경** · NVIDIA GeForce RTX 4090

연구 코드는 정리 후 추가할 예정입니다.
