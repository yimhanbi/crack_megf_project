# crack_megf_project

저조도, 그림자, 젖은 표면 등 촬영 환경이 달라져도 구조물의 균열을 픽셀 단위로 찾는 석사 연구 프로젝트입니다. 제안 모델 **MEG-Mamba**는 입력 영상에서 환경 단서를 추정하고, 이를 활용해 균열 특징을 보정합니다.

## 모델 구조

### Figure 3. MEG-Mamba 전체 구조

![MEG-Mamba 전체 모델 구조](./figure-3.png)

SAVSS 백본은 서로 다른 해상도에서 균열의 구조적 특징을 추출합니다. MEGF는 EDE가 추출한 환경 단서를 이용해 각 해상도의 특징을 보정하고, 디코더는 이를 합쳐 최종 균열 마스크를 생성합니다.

### Figure 4. EDE 환경 단서 추출

![EDE의 환경 단서 추출 과정](./figure-4.png)

EDE는 영상 패치의 특징을 환경 프로토타입과 비교해 세 가지 단서를 생성합니다. 영상 전체의 환경 특성, 위치별 환경 특성, 그리고 각 위치의 프로토타입 매칭이 얼마나 뚜렷한지를 나타내는 값입니다.

### Figure 5. MEGF 특징 보정

![MEGF의 보정 분기와 게이트 분기](./figure-5.png)

보정 분기는 환경 단서에 따라 균열 특징의 보정값을 계산하고, 게이트 분기는 위치별로 보정을 얼마나 적용할지 결정합니다. 이렇게 조절한 보정값을 기존 구조 특징에 반영합니다.

## 석사학위 논문

[Environmental Robustness and Multi-Cue Adaptive Fusion for Structural Crack Segmentation (PDF)](./thesis-upload.pdf)

임한비(Hanbi Yim) · 한양대학교 대학원

## 기술 스택

- **언어 및 프레임워크** · Python, PyTorch
- **모델** · Mamba 기반 Visual State Space, MEG-Mamba
- **실험 환경** · NVIDIA GeForce RTX 4090

연구 코드는 정리 후 추가할 예정입니다.
