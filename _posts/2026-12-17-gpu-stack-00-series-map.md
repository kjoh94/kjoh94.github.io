---
layout: post
title: "GPU HW→SW 스택 0편 — 시리즈 지도: vLLM에서 GPU 실리콘까지"
date: 2026-12-17 09:00:00 +0900
categories: [gpu, systems]
tags: [gpu, rocm, cuda, vllm, gpu-driver, gpu-architecture, 3brown, gpu-stack-series]
---

> **GPU HW→SW 스택 시리즈** · 0/17 · 이 글이 시리즈 지도이자 전체 목차예요.  
> → 다음: 1. GPU 하드웨어의 뼈대: CPU와 무엇이 다른가 (준비 중)

> 이 글은 공개 자료(AMD ROCm·GPUOpen 문서, NVIDIA CUDA 문서, Linux 커널 문서, 각 오픈소스 저장소)만 사용했고, 어떤 회사의 공식 입장도 아닙니다.

> **처음이라면 이것만 기억하세요.** vLLM이 토큰 하나를 만들 때, 그 요청은 **서빙 프레임워크 → PyTorch → 커널 라이브러리 → 런타임 → 사용자 모드 드라이버 → 커널 드라이버 → GPU** 7개 층을 내려가요. 서빙 프레임워크는 **하나**면 되고(vLLM 자리에 llama.cpp가 와도 돼요), NVIDIA와 AMD는 **커널 라이브러리부터** 갈라져요. 그리고 평소의 커널 launch는 커널 드라이버까지 내려가지 않고, **사용자 공간에서 큐에 패킷을 쓰고 도어벨을 누르는 것**으로 끝나요. 이 시리즈는 이 지도의 맨 아래(실리콘)부터 하나씩 쌓아 올려요.

선수 글: [tokens 0편 — prefill·decode와 TTFT/TPS](/blog/2026/10/30/tokens-00-prologue-prefill-decode/), [PyTorch 4장 — ATen dispatcher](/blog/2026/10/25/pytorch-04-aten-dispatcher/), [PyTorch 11장 — LLM 추론](/blog/2026/10/25/pytorch-11-llm-inference/), [온디바이스 LLM 1장 — Roofline과 메모리 대역폭](/blog/2026/11/16/ondevice-llm-01-roofline-bandwidth/)

GPU에서 LLM을 돌려 본 사람은 많아요. `pip install vllm` 하고 모델 이름을 넣으면 토큰이 나오죠. 그런데 "그 토큰 하나를 만들려고 GPU 안에서 정확히 무슨 일이 일어났나?"라고 물으면, 대부분 어딘가에서 설명이 끊겨요. PyTorch까지는 알겠는데 `hipLaunchKernel` 다음은 모르겠고, warp는 아는데 그게 칩의 어느 블록에서 도는지는 흐릿하고, "context"라는 단어는 세 군데서 서로 다른 뜻으로 나와요.

이 시리즈는 그 끊긴 구간을 잇는 게 목표예요. 0편인 이 글은 **지도**예요. 전체 스택을 한 장으로 보여 주고, 각 층에 무엇이 있는지, NVIDIA와 AMD가 어디서 갈라지는지, 그리고 1~17편이 지도의 어느 칸을 맡는지를 정리해요. 본격적인 하드웨어 설명은 1편부터 시작하니까, 여기서는 **"어디에 무엇이 있는지"만** 잡고 가면 돼요.

## 0. 비유로 먼저

### 0-1. 주문서 한 장이 공장 작업자에게 닿기까지

![토큰 하나가 내려가는 길](/assets/img/posts/2026-12-17-gpu-stack-00-series-map/fig01.jpg)

**그림 1.** 온라인 주문 하나가 공장 작업자 손에 닿는 과정을 떠올려 보세요.

| 공장 비유 | GPU 스택 | 하는 일 |
|---|---|---|
| 주문 접수 센터 | **vLLM** (서빙 프레임워크) | 여러 손님의 주문을 모아 이번 배치에 무엇을 만들지 정함 |
| 공장장 | **PyTorch** | 주문을 "어떤 공정을 어떤 순서로" 할지 연산 목록으로 바꿈 |
| 표준 작업 지시서 | **커널 라이브러리** (cuBLAS, hipBLASLt, FlashAttention…) | 공정 하나를 기계가 바로 실행할 수 있는 작업서(GPU 코드)로 준비 |
| 물류 사무실 | **런타임** (CUDA runtime, HIP runtime) | 작업서를 어느 라인에 보낼지, 재료(메모리)는 어디 둘지 처리 |
| 컨베이어 벨트 | **사용자 모드 드라이버** (libcuda, ROCr) | 작업서를 벨트(큐)에 올리고 공장에 벨을 누름(도어벨) |
| 건물 관리실 | **커널 드라이버** (nvidia.ko, amdgpu+KFD) | 벨트 설치·출입 권한·창고 배정. **매 주문마다 오지는 않음** |
| 공장 문지기 → 작업반 → 작업자 | **CP → SM/CU → warp/wave → 레인** | 작업서를 읽어 작업반에 나눠 주고, 작업자 32명이 같은 동작을 동시에 |

이 비유에서 제일 중요한 줄은 "건물 관리실은 매 주문마다 오지 않는다"예요. 벨트를 설치하고 창고를 배정할 때만 관리실(커널 드라이버, 시스템 콜)이 등장하고, 평소 주문은 컨베이어 벨트에 올리고 벨만 누르면 끝나요. GPU가 커널 수백 개를 1초에 수만 번 받을 수 있는 이유가 여기 있어요. 4절에서 그림으로 다시 봐요.

### 0-2. 왜 맨 아래(하드웨어)부터 보나

SW 쪽에서 GPU를 오래 다뤄 본 사람일수록 위에서 아래로 내려가며 공부하기 쉬워요. 그런데 그렇게 하면 아래층 단어가 나올 때마다 "일단 넘어가고" 쌓이게 돼요. **큐, 도어벨, VMID, occupancy, context** 같은 단어는 전부 하드웨어 블록 하나에 대응하는 말이라서, 그 블록을 먼저 보면 위층 API가 "왜 그렇게 생겼는지"가 저절로 풀려요.

- `cudaStream`/`hipStream`이 왜 있나? → 하드웨어에 **큐가 여러 개** 있고, ACE가 여러 큐를 동시에 읽어서(1편, 10편).
- 레지스터를 많이 쓰는 커널은 왜 느려지나? → 한 SIMD에 올라갈 수 있는 **wave 수가 줄어서**(8편, 9편).
- 프로세스 두 개가 같은 GPU를 쓰면 주소가 왜 안 섞이나? → GPU MMU가 **VMID**로 페이지 테이블을 골라서(5편, 6편).
- LLM decode는 왜 계산 장치가 놀고 있나? → 매 토큰 가중치 전체를 **HBM에서 읽어야** 해서(4편, 17편).

그래서 이 시리즈는 **실리콘에서 시작해 vLLM으로 올라가고**, 마지막 17편에서 LLM 추론 한 스텝을 위에서 아래로 한 번에 관통해요.

## 1. 이 시리즈가 답하려는 질문

한 문장으로 쓰면 이거예요.

> **"vLLM이 토큰 하나를 만들 때, 그 요청은 GPU 하드웨어까지 어떤 층을 거쳐 내려가고, 하드웨어는 그 일을 어떻게 나눠 처리하는가?"**

이걸 세 개의 작은 질문으로 나눠요.

1. **층(layer)의 질문** — 각 층의 이름과 실제 파일(라이브러리, 장치 파일)은 무엇이고, 층 사이에는 무엇이 오가나? (14편이 정리, 10·12·15편이 보강)
2. **하드웨어의 질문** — 명령을 받는 블록(CP), 일을 나누는 블록(ACE), 실제로 계산하는 블록(SM/CU/WGP)과 메모리 계층은 어떻게 생겼나? (1~13편)
3. **응용의 질문** — LLM의 prefill·decode, GEMM·attention 커널은 이 지도 위를 어떻게 흐르나? (17편)

비교 축은 항상 **NVIDIA(CUDA, SM, warp) ↔ AMD(ROCm, RDNA/CDNA, CU·WGP, wave)** 두 개예요. AMD 쪽은 사용자 모드 스택이 전부 오픈소스라 층 내부까지 들여다볼 수 있고, NVIDIA 쪽은 가장 많이 쓰이니 대응표로 나란히 둬요.

## 2. 스택 한 장으로

![두 스택 나란히](/assets/img/posts/2026-12-17-gpu-stack-00-series-map/fig02.jpg)

**그림 2.** 같은 vLLM 아래 두 갈래의 스택. 위의 두 층(vLLM, PyTorch)은 **같은 소스 코드를 각자 빌드**한 것이고, 커널 라이브러리부터 완전히 다른 구현이에요.

먼저 표로 정리하고, 아래에서 층마다 설명할게요.

| 층 | 하는 일 | AMD (ROCm) | NVIDIA (CUDA) | 주로 다루는 편 |
|---|---|---|---|---|
| 서빙 프레임워크 | 요청 스케줄링, 배치, KV cache 관리 | vLLM (ROCm 빌드) | vLLM (CUDA 빌드) | 14, 17 |
| 프레임워크 | 연산 그래프, 텐서, 연산 → 커널 선택 | PyTorch ROCm 빌드 (`torch.cuda` 그대로) | PyTorch CUDA 빌드 | 14, 17 |
| 커널·라이브러리 | GEMM, attention 등 실제 GPU 코드 | rocBLAS, hipBLASLt, Composable Kernel, Triton, AITER | cuBLAS, cuDNN, CUTLASS, FlashAttention, Triton | 8, 13 |
| 런타임 API | 메모리 할당, 스트림, 커널 launch API | HIP runtime (`libamdhip64`) | CUDA runtime (`libcudart`) | 10, 14 |
| 공통 런타임 | HIP·OpenCL이 공유하는 장치 추상화 | ROCclr | (대응 층 없음) | 14 |
| 사용자 모드 드라이버 | 큐 생성, 패킷 기록, 코드 오브젝트 로드 | ROCr = HSA runtime, ROCt thunk(`libhsakmt`) 포함 → `libhsa-runtime64` | CUDA driver (`libcuda`, PTX JIT 포함) | 10, 12 |
| 커널 드라이버 | 메모리 매핑, 큐·주소 공간 설정, 스케줄링 펌웨어 | `amdgpu` + KFD (`/dev/kfd`, `/dev/dri/renderD*`) | `nvidia.ko` + `nvidia-uvm.ko` (`/dev/nvidia*`) | 5, 6, 10 |
| 하드웨어 | CP·ACE → SE → WGP/CU → SIMD | AMD GPU (RDNA, CDNA) | NVIDIA GPU (GPC → TPC → SM) | 1~13 |

### 2-1. 서빙 프레임워크: 하나면 된다

서빙 프레임워크는 "여러 사용자의 요청을 받아, 이번 GPU 스텝에서 어떤 토큰들을 같이 계산할지" 정하는 층이에요. vLLM이라면 continuous batching, PagedAttention으로 나눈 KV cache 블록 배정, CUDA/HIP Graph 캡처 같은 일을 해요([tokens 6편](/blog/2026/10/31/tokens-06-continuous-batching/), [tokens 4편](/blog/2026/10/31/tokens-04-kv-cache/)에서 다룬 내용이에요).

이 시리즈에서 중요한 점은 **이 자리에 프레임워크는 하나만 있으면 된다**는 거예요. 예시로는 vLLM을 쓰지만, llama.cpp가 와도 아래 이야기는 그대로예요. vLLM은 시작할 때 플랫폼을 감지해서(소스의 `vllm/platforms/cuda.py`, `vllm/platforms/rocm.py`) 같은 파이썬 코드가 CUDA 빌드 또는 ROCm 빌드의 PyTorch 위에서 돌아요.

한 가지만 구분해 두면 좋아요. **llama.cpp가 이 자리에 오면 그 아래의 PyTorch 층이 빠지고 ggml이 그 자리를 채워요.** llama.cpp는 PyTorch를 쓰지 않고, 자체 텐서 라이브러리 ggml의 CUDA 백엔드(`ggml-cuda`)를 쓰거든요. ROCm에서는 이 CUDA 소스를 HIP으로 컴파일해서 같은 커널이 HIP runtime 위에서 돌아요. 즉 **런타임 층부터 아래는 vLLM이든 llama.cpp든 똑같아요.**

> **TensorRT-LLM은 층이 아니에요.** "vLLM → TensorRT-LLM → PyTorch"처럼 한 줄에 끼워 넣기 쉬운데, TensorRT-LLM은 NVIDIA GPU 전용의 **별도 추론 엔진**이에요. 서빙 프레임워크 자리 옆에 나란히 서는 다른 길이고, vLLM 아래에 깔리는 층이 아니에요([TensorRT-LLM 글](/blog/2026/10/29/tensorrt-llm-huggingface/) 참고).

### 2-2. 프레임워크: PyTorch는 ROCm에서도 `torch.cuda`

PyTorch는 `torch.matmul(a, b)` 같은 호출을 [ATen dispatcher](/blog/2026/10/25/pytorch-04-aten-dispatcher/)로 보내고, 텐서가 GPU에 있으면 CUDA dispatch key에 등록된 커널을 골라요. 흥미로운 점은 **ROCm 빌드의 PyTorch도 `torch.cuda` 인터페이스를 그대로 쓴다**는 거예요. `device="cuda"`라고 쓰면 AMD GPU에서도 돌아가고, `torch.version.hip`에 값이 있으면 ROCm 빌드예요. PyTorch 소스의 CUDA 코드를 빌드할 때 HIP 코드로 변환(hipify)해서 컴파일하기 때문이에요.

그래서 "PyTorch 코드를 GPU 종류에 상관없이 그대로 돌린다"는 목표가 위의 두 층에서는 이미 이루어져 있어요. 차이는 그 아래에서 생겨요.

### 2-3. 커널·라이브러리: 실제로 갈라지는 곳

GPU에서 실제로 도는 코드는 이 층에 있어요. LLM에서 시간의 대부분을 쓰는 건 GEMM(선형층)과 attention이고, 각각 이런 라이브러리가 담당해요.

- **NVIDIA**: GEMM은 cuBLAS/cuBLASLt(그리고 그 안에서 쓰는 CUTLASS 계열 커널), attention은 FlashAttention이나 FlashInfer, 그 외 융합 커널은 Triton으로 생성.
- **AMD**: GEMM은 rocBLAS/hipBLASLt, 템플릿 커널 라이브러리 Composable Kernel(CK), Triton(ROCm 백엔드), 그리고 LLM용 고성능 커널 모음 AITER.

커널은 결국 **ISA로 컴파일된 코드 오브젝트**예요. 컴파일러가 이 코드에 레지스터를 몇 개 쓸지 정하고(8편), 그 코드가 행렬 유닛 명령(Tensor Core, WMMA/MFMA)을 얼마나 잘 쓰는지가 성능을 정해요(13편).

### 2-4. 런타임 API: cudart와 HIP runtime

`cudaMalloc`, `cudaMemcpyAsync`, `cudaStreamCreate`, `cudaLaunchKernel` 같은 함수가 이 층이에요. AMD의 HIP은 이 API를 거의 1:1로 따라 만든 거라 이름만 `hip`로 바뀌어요(`hipMalloc`, `hipLaunchKernel`). 구현 라이브러리는 각각 `libcudart`와 `libamdhip64`예요.

NVIDIA에는 **API가 두 겹** 있다는 점도 기억해 두세요. 우리가 보통 쓰는 runtime API(`cuda*`) 밑에 driver API(`cu*`, `libcuda`)가 있고, runtime API는 처음 호출될 때 context를 알아서 만들어 주는 편의층이에요. 이 둘의 관계는 14편에서 자세히 봐요.

### 2-5. ROCclr: AMD에만 있는 "공통 런타임"

AMD 스택에는 NVIDIA에 직접 대응하는 것이 없는 층이 하나 있어요. **ROCclr**(ROCm Common Language Runtime)예요. AMD는 HIP과 OpenCL 두 언어 런타임을 제공하는데, 둘이 공통으로 쓰는 장치 관리·메모리·명령 제출 로직을 ROCclr에 모아 뒀어요. 소스로 보면 **CLR 저장소** 안에 `hipamd`(HIP 구현), `opencl`, `rocclr`이 함께 들어 있어요. 그래서 "HIP runtime → ROCclr"는 별개의 라이브러리 두 개라기보다, **HIP API 구현이 공통 런타임 코드를 부르는 구조**로 이해하면 정확해요.

### 2-6. 사용자 모드 드라이버: ROCr(HSA)와 libcuda

여기가 "컨베이어 벨트"예요. GPU에 일을 보내는 실제 작업이 이 층에서 일어나요.

- **AMD — ROCr(ROCm Runtime) = HSA runtime.** HSA(Heterogeneous System Architecture) 표준의 런타임 구현이에요. **AQL 패킷**(64바이트 고정 크기의 커널 dispatch 명령)을 사용자 모드 큐에 쓰고, **signal**로 완료를 기다리고, 코드 오브젝트를 로드해요. 그 밑에서 커널 드라이버와 ioctl로 대화하는 얇은 층이 **ROCt thunk**(`libhsakmt`)인데, 예전에는 별도 라이브러리였지만 **지금은 ROCr 안에 합쳐져 `libhsa-runtime64` 하나로 빌드돼요**(ROCm 6.3 무렵부터 배포판 패키지에서 별도 `libhsakmt.so`가 사라졌어요).
- **NVIDIA — CUDA driver(`libcuda`).** context·모듈 관리, PTX를 실제 GPU ISA(SASS)로 바꾸는 JIT 컴파일, 명령 제출을 모두 맡아요. 이 라이브러리는 **비공개**라서 내부 동작은 공개 문서 수준까지만 볼 수 있어요. 재미있는 점: `libcuda`는 GPU 드라이버 패키지와 함께 설치되고, `libcudart`가 실행 중에 동적으로 불러와요(그래서 `ldd`로는 안 보일 수 있어요, 9절).

### 2-7. 커널 드라이버: amdgpu + KFD, nvidia.ko + nvidia-uvm

리눅스 커널 안의 층이에요.

- **AMD**: `amdgpu` 드라이버가 그래픽·디스플레이·메모리 관리 전체를 맡고, 그 안의 **KFD**(Kernel Fusion Driver)가 compute 쪽을 맡아요. ROCm 프로세스는 `/dev/kfd`를 열어 큐를 만들고, GPU 메모리는 `/dev/dri/renderD*` 렌더 노드를 통해 다뤄요. 둘 다 오픈소스이고 리눅스 커널 트리에 들어 있어요.
- **NVIDIA**: `nvidia.ko`가 장치 전체를, `nvidia-uvm.ko`가 unified memory(페이지 폴트로 CPU·GPU 사이 페이지를 옮기는 기능)를 맡아요. 장치 파일은 `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm` 등이에요. 커널 모듈은 2022년부터 오픈소스 버전(open-gpu-kernel-modules)이 공개됐지만, 그 위의 `libcuda`는 여전히 비공개예요.

이 층이 하는 일은 **"설치와 권한"**이에요. GPU 가상 주소 공간 만들기(5·6편), 큐 만들기와 하드웨어 슬롯에 올리기(10편), 메모리 할당과 매핑. 매 커널 launch마다 호출되는 층이 아니라는 게 핵심이에요.

### 2-8. 하드웨어: CP에서 레인까지

맨 아래는 실리콘이에요. CPU가 보낸 명령을 처음 받는 **Command Processor(CP)**, 커널을 workgroup 단위로 쪼개 나눠 주는 **ACE**(Asynchronous Compute Engine), 실제로 계산하는 **WGP/CU(AMD) · SM(NVIDIA)**, 그리고 L2 캐시와 HBM 메모리 컨트롤러. 5절에서 줌인해서 봐요.

## 3. 두 스택은 어디서 갈라지나

그림 2를 다시 보면 패턴이 보여요.

1. **위 두 층은 "같은 코드, 다른 빌드"예요.** vLLM과 PyTorch는 소스가 하나이고, 빌드할 때 CUDA 또는 ROCm을 고를 뿐이에요. 사용자 코드(`device="cuda"`)는 바꿀 필요가 없어요.
2. **커널 라이브러리부터 "다른 코드"예요.** 같은 GEMM이라도 cuBLAS와 hipBLASLt는 완전히 다른 구현이고, 하드웨어 특성(warp 32 vs wave 64, Tensor Core vs MFMA 타일 크기)에 맞춰 따로 튜닝돼요. 성능 차이는 대부분 여기서 나요.
3. **AMD는 층이 더 잘게 나뉘고 전부 보여요.** HIP → ROCclr → ROCr(HSA) → thunk → KFD/amdgpu. 각 층이 오픈소스라서 "launch 하나가 어떤 패킷이 되는지"를 소스와 로그로 따라갈 수 있어요. 이 시리즈가 하드웨어 동작을 설명할 때 AMD 경로를 기준으로 삼는 이유예요.
4. **NVIDIA는 두 층으로 단단하게 묶여 있어요.** cudart → libcuda → nvidia.ko. 층 수는 적지만 중간(libcuda)이 비공개라, 내부는 공개 문서와 프로파일러로 관찰하는 수밖에 없어요.

텍스트로 한 번 더 그리면 이래요.

```text
            [ vLLM ]  ← 서빙 프레임워크는 하나 (llama.cpp라면 PyTorch 대신 ggml)
                |
            [ PyTorch ]  (torch.cuda — ROCm 빌드도 같은 API)
           /              AMD (ROCm)            NVIDIA (CUDA)
   rocBLAS/hipBLASLt     cuBLAS/cuDNN
   CK/Triton/AITER       FlashAttention/Triton
       |                     |
   HIP runtime           CUDA runtime (libcudart)
   (libamdhip64)             |
       |                     |
   ROCclr                    |   ← 대응 층 없음
       |                     |
   ROCr (HSA runtime,    CUDA driver (libcuda)
   thunk 포함)               |
       |                     |
   amdgpu + KFD          nvidia.ko + nvidia-uvm.ko
       |                     |
   AMD GPU               NVIDIA GPU
```

## 4. 커널 launch 한 번의 여행

지도를 "정적인 층"으로만 보면 감이 덜 와요. 커널 하나가 실제로 이 층들을 어떻게 지나가는지 따라가 볼게요. AMD 경로가 공개돼 있으니 AMD로 봐요.

![커널 launch 한 번의 여행](/assets/img/posts/2026-12-17-gpu-stack-00-series-map/fig03.jpg)

**그림 3.** `torch.matmul` 하나가 GPU 레인에서 실행되기까지.

1. **PyTorch**가 텐서 모양과 자료형을 보고 커널을 골라요(예: hipBLASLt의 GEMM 커널).
2. 라이브러리는 **`hipLaunchKernel`**(또는 그에 해당하는 내부 호출)을 부르고, HIP runtime 구현은 ROCclr의 공통 코드로 넘어가요.
3. **ROCr**가 커널 주소, grid/workgroup 크기, 인자 버퍼 주소를 담은 **AQL 패킷(64바이트)**을 사용자 모드 큐에 써요. 이 큐는 GPU와 CPU가 같이 보는 메모리 위의 **링 버퍼**예요.
4. 큐의 write 포인터를 올리고 **도어벨**(GPU의 특정 레지스터 주소)에 값을 써서 "새 일이 있다"고 알려요. 이 쓰기는 PCIe 너머 GPU 레지스터에 대한 메모리 쓰기(MMIO)일 뿐, **시스템 콜이 아니에요.**
5. GPU의 **CP**가 패킷을 읽어 해석하고, **ACE**가 커널을 workgroup으로 쪼개 셰이더 엔진(SPI)에 보내요.
6. workgroup이 **WGP/CU**에 배정되고, 그 안의 wave들이 **SIMD**의 슬롯에 올라 레인 32개(또는 64개)가 같은 명령을 실행해요.
7. 커널이 끝나면 패킷에 지정된 **signal** 값이 바뀌고, 호스트는 그 값을 보고 완료를 알아요(12편).

이 과정에서 **커널 드라이버는 등장하지 않아요.** KFD는 3단계의 큐를 "처음 만들 때"(ioctl) 등장하고, 큐를 하드웨어 슬롯에 올리고 내리는 일은 스케줄링 펌웨어와 함께 처리해요. NVIDIA도 공개된 범위에서 보면 사용자 공간에서 명령 버퍼를 채우고 GPU에 알리는 비슷한 구조이지만, `libcuda` 내부가 비공개라 이 시리즈에서는 AMD 경로로 자세히 봐요. 큐·링·도어벨은 10편, 패킷이 CP에 들어간 뒤의 일은 1편과 7편이 맡아요.

> **왜 이게 LLM에서 중요하냐면**, decode 한 스텝에 커널이 수백 개 들어가거든요. launch 하나에 수 마이크로초씩만 들어도 모이면 milliseconds가 돼요. vLLM이 decode를 CUDA/HIP Graph로 캡처해 "한 번에 재생"하는 이유가 이거예요(17편).

## 5. 칩 안으로 줌인

이제 맨 아래층을 확대해 볼게요. 1~4편에서 하나씩 자세히 다루지만, 이름과 포함 관계만 먼저 잡아 두면 이후 편이 훨씬 편해요.

![칩 → WGP → SIMD → wave → 레인](/assets/img/posts/2026-12-17-gpu-stack-00-series-map/fig04.jpg)

**그림 4.** RDNA 기준 이름으로 본 GPU 계층. 괄호는 NVIDIA에서 비슷한 위치에 있는 이름이에요.

- **GPU 칩**: 맨 앞에 명령을 받는 **CP**와 커널을 나누는 **ACE**가 있고, 계산 블록이 **셰이더 엔진(SE) → 셰이더 어레이 → WGP** 계층으로 여러 개 배치돼요. 모두가 공유하는 **L2 캐시**와 **메모리 컨트롤러**(HBM 또는 GDDR)가 있어요. NVIDIA에서는 **GPC → TPC → SM** 계층이 비슷한 역할이에요.
- **WGP(Work Group Processor) = CU 2개**: RDNA에서는 CU 두 개가 묶여 WGP 하나를 이루고, WGP 안의 CU 하나에 **SIMD32**가 2개씩 있어요. WGP가 공유하는 온칩 메모리 **LDS**(RDNA 기준 128 KB)가 NVIDIA의 **shared memory**에 해당해요. NVIDIA SM은 내부가 **서브파티션 4개**로 나뉘고, 각 서브파티션에 warp 스케줄러가 있어요. CDNA(데이터센터용)와 이전 GCN에는 WGP 개념이 없고 CU가 기본 단위예요.
- **SIMD 하나에 wave 여러 개**: 한 SIMD에는 wave가 여러 개 동시에 "올라가" 있어요(RDNA2·3 기준 SIMD당 슬롯 16개). 각 wave의 PC와 레지스터가 칩 안에 따로 있어서, 메모리를 기다리는 wave 대신 준비된 wave를 **사이클마다 비용 없이** 골라 실행해요. 이게 GPU가 메모리 지연을 가리는 방법이에요(9편).
- **wave = 레인 32개**: wave 안의 32개 레인은 같은 명령을 각자 다른 데이터로 실행해요. if문이 갈리면 **EXEC 마스크**로 일부 레인을 끄고 양쪽 경로를 차례로 돌아요(3편).

## 6. 같은 개념, 다른 이름

NVIDIA와 AMD 문서를 오갈 때 제일 먼저 부딪히는 게 용어예요. 이 표를 매 편마다 펴 놓고 읽으면 돼요.

![용어 대응](/assets/img/posts/2026-12-17-gpu-stack-00-series-map/fig05.jpg)

**그림 5.** 매 편에서 쓰는 용어 대응표.

| 개념 | NVIDIA | AMD (RDNA) | AMD (CDNA) |
|---|---|---|---|
| 연산 유닛 묶음 | SM (Streaming Multiprocessor) | WGP = CU 2개 | CU |
| 함께 움직이는 스레드 묶음 | warp (32 threads) | wave32 기본, wave64 가능 | wave64 |
| 레인을 부르는 이름 | CUDA core | stream processor | stream processor |
| 온칩 공유 메모리 | shared memory | LDS | LDS |
| 행렬 전용 유닛 | Tensor Core | WMMA 명령 (RDNA3~) | Matrix Core (MFMA 명령) |
| 커널 언어 · 런타임 | CUDA · cudart | HIP · libamdhip64 | HIP · libamdhip64 |
| 집단 통신 | NCCL | RCCL | RCCL |
| 프로파일러 | Nsight Systems · Nsight Compute | rocprofv3 · ROCm Compute Profiler | 같음 |

두 가지 함정만 미리 짚을게요.

- **"CUDA core 1만 개"는 CPU 코어 1만 개가 아니에요.** CUDA core나 stream processor는 독립적으로 명령을 가져와 실행하는 코어가 아니라, SIMD 안의 **레인 하나**를 부르는 마케팅 이름이에요. CPU 코어에 해당하는 건 오히려 SM이나 CU 쪽에 가까워요(2편).
- **"context"는 세 가지 뜻으로 나와요.** CUDA context(프로세스가 GPU를 쓰기 위한 상태 묶음, 런타임 층), wave의 실행 context(PC·레지스터, 하드웨어 층, 9편), AMD 그래픽의 context roll(파이프라인 상태 레지스터 뱅크, 11편). 이름만 같고 전부 다른 층의 이야기예요.

## 7. 18편 로드맵

![시리즈 지도](/assets/img/posts/2026-12-17-gpu-stack-00-series-map/fig06.jpg)

**그림 6.** 각 편이 지도의 어느 층을 맡는지. 아래에서 위로 쌓아 올리고, 17편에서 한 번에 관통해요.

| 편 | 제목 | 한 줄 요약 | 층 |
|---|---|---|---|
| 00 | **시리즈 지도: vLLM에서 GPU 실리콘까지** (이 글) | 전체 스택과 편별 위치 | 전체 |
| 01 | GPU 하드웨어의 뼈대: CPU와 무엇이 다른가 | CP·ACE·SE·WGP·L2·메모리 컨트롤러·DMA로 칩 전체 블록도 익히기 | HW |
| 02 | SM vs CU vs WGP: warp·wave·SIMD 용어 정리와 Xclipse | 제조사마다 다른 이름을 한 그림 위에 대응, 모바일 RDNA 파생 GPU까지 | HW |
| 03 | SIMT와 실행 마스크: 갈라지는 if문을 GPU는 어떻게 처리하나 | EXEC 마스크, divergence, reconvergence, Volta 이후 독립 스레드 스케줄링 | HW |
| 04 | 메모리 계층: 레지스터·LDS/shared memory·캐시·HBM | 용량·지연·대역폭 계층, 왜 decode는 대역폭에 묶이나(roofline) | HW·메모리 |
| 05 | GPU의 MMU와 가상 메모리: page table, unified memory | GPU 가상 주소, 페이지 테이블 워크, 페이지 폴트, UM·SVM·HMM | 메모리·드라이버 |
| 06 | 프로세스마다 다른 GPU 주소 공간: VMID와 PASID | 여러 프로세스의 GPU 주소 공간을 VMID로 구분, PASID와의 차이 | 메모리·드라이버 |
| 07 | 삼각형 하나가 그려지기까지: 그래픽 파이프라인과 Command Processor | 드라이버 → 링 → CP → 파이프라인, compute가 갈라지는 곳(ACE) | HW·명령 |
| 08 | 커널이 하드웨어에 실리기까지: 컴파일러, SGPR/VGPR 할당, occupancy | 레지스터 수·LDS·wave 슬롯이 동시 실행 wave 수를 정하는 원리 | 컴파일러·HW |
| 09 | SIMD 하나에 wave 여러 개: in-flight wave와 비용 없는 전환 | 사이클 단위 wave 선택, 왜 전환 비용이 0인가, preemption은 왜 비싼가 | HW |
| 10 | PM4 패킷, 큐·링·도어벨: CPU가 GPU에 일을 알리는 방법 | PM4/AQL 패킷, rptr/wptr, 도어벨, 사용자 모드 큐와 MQD/HQD | 드라이버·HW |
| 11 | AMD context roll: "context"라는 단어가 헷갈리는 이유 | 그래픽 상태 뱅크 전환, 9편의 wave context와 비교 | HW(그래픽) |
| 12 | 동기화와 atomics: barrier, s_waitcnt, fence, 메모리 순서 | workgroup barrier, 메모리 대기 카운터, 호스트-GPU fence·signal | HW·런타임 |
| 13 | 행렬 전용 유닛: NVIDIA Tensor Core, AMD WMMA/MFMA | D = A×B + C 타일 명령, 자료형(FP16/BF16/FP8/INT8), 타일 크기와 성능 | HW |
| 14 | SW 스택 전체 비교: vLLM → PyTorch → 런타임 → 드라이버 → GPU | 이 글의 그림 2를 라이브러리 파일 단위로 검증, runtime vs driver API | SW 전체 |
| 15 | 들여다보기: rocprof·Nsight로 보는 스택의 각 층 | API 호출·커널·복사·HW 카운터를 시간축에서, Perfetto 형식 | 관찰 |
| 16 | 여러 GPU가 함께 일할 때: P2P, NCCL/RCCL, NVLink/Infinity Fabric | 텐서 병렬과 all-reduce, P2P 주소 공간, 토폴로지 | 확장 |
| 17 | 응용: LLM 추론 — prefill/decode와 GEMM/attention 커널이 스택을 내려가는 길 | decode 한 스텝을 vLLM에서 wave까지 관통 | 전체 관통 |

묶어서 보면 다섯 부분이에요.

- **1부 칩의 뼈대(01~04)** — 블록도, 용어, 실행 모델, 메모리 계층. HW가 약하다면 여기만 제대로 읽어도 나머지가 쉬워져요.
- **2부 주소 공간(05~06)** — GPU도 자기 MMU와 페이지 테이블이 있고, 프로세스마다 주소 공간이 따로 있다는 것.
- **3부 명령이 실행되기까지(07~12)** — CP, 컴파일러와 occupancy, wave 전환, 큐·도어벨, 그래픽의 context roll, 동기화.
- **4부 가속과 스택(13~16)** — 행렬 유닛, SW 스택 검증, 프로파일러로 관찰, 멀티 GPU.
- **5부 응용(17)** — LLM 추론 한 스텝으로 전체를 다시 읽기.

## 8. LLM 추론은 이 지도 위를 어떻게 흐르나

마지막 17편의 예고편이에요. LLM이 토큰 하나를 만드는 decode 한 스텝은 이 지도의 거의 모든 칸을 지나가요.

![decode 한 스텝](/assets/img/posts/2026-12-17-gpu-stack-00-series-map/fig07.jpg)

**그림 7.** decode 한 스텝에서 각 층이 하는 일과, 그걸 다루는 편.

- **vLLM 스케줄러**가 이번 스텝에 계산할 요청들을 고르고 KV cache 블록을 배정해요(14·17편).
- **PyTorch**는 모델의 forward를 실행하는데, decode는 매번 같은 모양이라 vLLM이 미리 **CUDA/HIP Graph**로 캡처해 둔 커널 묶음을 한 번에 재생해요. launch 비용을 줄이는 장치예요(10·17편).
- **GEMM·attention 커널**이 행렬 유닛에 데이터를 타일 단위로 공급해요(13편).
- **런타임·큐·도어벨**을 거쳐 CP가 패킷을 읽어요(10·12편).
- **HBM·캐시·MMU** — decode는 매 토큰 **가중치 전체와 KV cache를 HBM에서 읽어야** 해요. 그래서 계산 장치가 아니라 **메모리 대역폭**이 속도의 상한을 정해요(4·5·6편).
- **SM/CU의 wave**들은 메모리를 기다리는 동안 다른 wave로 전환하면서 지연을 가려요. 그게 얼마나 잘 되는지가 occupancy예요(8·9편).

숫자 하나로 감을 잡아 볼게요. 8B 파라미터 모델을 FP16(파라미터당 2바이트)으로 두면 가중치가 약 16 GB예요. HBM 대역폭이 3.35 TB/s인 데이터센터 GPU(공개 사양 기준)에서 배치 1로 decode하면, 토큰 하나에 가중치를 한 번 다 읽는 데만

```text
16 GB ÷ 3.35 TB/s ≈ 4.8 ms   →   상한 ≈ 1 / 4.8 ms ≈ 약 210 tok/s
```

가 걸려요. 이 GPU의 행렬 연산 피크는 수백 TFLOPS인데, 배치 1 decode에서 실제로 필요한 계산은 토큰당 약 2 × 8B = 16 GFLOP, 초당 210토큰이면 3.4 TFLOPS 정도예요. **계산 장치의 대부분이 놀고 있는 거죠.** 이 계산은 [온디바이스 LLM 1장](/blog/2026/11/16/ondevice-llm-01-roofline-bandwidth/)의 roofline과 똑같은 식이고(KV cache 읽기와 실제 대역폭 이용률을 빼면 실측은 이보다 낮아요), 4편에서 메모리 계층과 함께, 17편에서 prefill과 비교하며 다시 봐요. 배치를 키우면 같은 가중치 읽기로 여러 토큰을 계산하니 이 상한이 올라가는데, 그게 vLLM이 continuous batching에 공을 들이는 이유예요.

## 9. 내 머신에서 층 확인해 보기

지도를 손으로 확인하는 방법이에요. GPU가 있는 리눅스 머신에서 해 보세요. (아래 명령은 이 글을 쓴 CPU 전용 환경에서는 실행하지 않았어요. 출력은 머신과 버전마다 달라서 예시 출력은 생략했어요.)

**1) 지금 PyTorch가 어느 스택 위에 있나**

```bash
python -c "import torch; print(torch.__version__, 'cuda:', torch.version.cuda, 'hip:', torch.version.hip, torch.cuda.is_available())"
```

`hip`에 값이 있으면 ROCm 빌드, `cuda`에 값이 있으면 CUDA 빌드예요. 둘 다 `torch.cuda.is_available()`로 확인한다는 게 2-2절의 내용이에요.

**2) 런타임·커널 라이브러리 층 보기**

```bash
TORCH_LIB=$(python -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
# AMD (ROCm 빌드)
ldd $TORCH_LIB/libtorch_hip.so | grep -E 'amdhip64|hsa-runtime|rocblas|hipblaslt'
# NVIDIA (CUDA 빌드)
ldd $TORCH_LIB/libtorch_cuda.so | grep -E 'cudart|cublas|cudnn'
```

NVIDIA 쪽에서 `libcuda.so`가 안 보여도 정상이에요. `libcudart`가 실행 중에 불러오거든요. 파이썬에서 GPU 텐서를 하나 만든 뒤 `grep libcuda /proc/<pid>/maps`로 보면 나타나요.

**3) 커널 드라이버 층 보기**

```bash
lsmod | grep -E '^amdgpu|^nvidia'            # 커널 모듈
ls -l /dev/kfd /dev/dri/renderD* 2>/dev/null  # AMD 장치 파일
ls -l /dev/nvidia* 2>/dev/null                # NVIDIA 장치 파일
rocminfo | head -40                           # AMD: HSA 에이전트(=CPU, GPU)와 큐 정보
nvidia-smi                                    # NVIDIA: 드라이버 버전과 GPU 상태
```

**4) 커널 드라이버는 정말 매 launch마다 안 불리나**

```bash
strace -f -e trace=openat,ioctl -o trace.txt   python -c "import torch; x=torch.ones(1024, device='cuda'); [x.add_(1) for _ in range(1000)]; torch.cuda.synchronize()"
grep -cE 'kfd|nvidia' trace.txt
```

커널을 1000번 launch했지만, ioctl은 대부분 초기화(장치 열기, 메모리·큐 생성) 구간에 몰려 있을 거예요. 4절에서 말한 "평소 launch는 사용자 공간에서 끝난다"를 직접 확인하는 실험이에요. AMD라면 `AMD_LOG_LEVEL=3`을 붙여 실행하면 HIP/CLR 런타임 로그로 launch와 큐 동작이 보여요(15편에서 프로파일러로 더 깔끔하게 봐요).

## 흔한 오해 다섯 가지

| 오해 | 실제 | 다루는 편 |
|---|---|---|
| "TensorRT-LLM은 vLLM과 PyTorch 사이의 층이다" | NVIDIA 전용 **별도 엔진**. 서빙 자리 옆에 나란히 서는 다른 길 | 14 |
| "ROCm PyTorch는 `torch.rocm` 같은 다른 API를 쓴다" | `torch.cuda` 그대로. `device="cuda"`로 AMD GPU에서 돈다 | 14 |
| "커널 launch마다 커널 드라이버(시스템 콜)를 거친다" | 평소엔 사용자 모드 큐에 패킷 + 도어벨. 드라이버는 큐·메모리를 만들 때 등장 | 10 |
| "warp와 wave는 다른 개념이다" | 같은 개념(함께 움직이는 스레드 묶음). 크기만 32/64로 다를 수 있음 | 2 |
| "TOPS/TFLOPS가 크면 LLM이 빨라진다" | 배치 1 decode는 HBM 대역폭이 상한. 계산 피크는 대부분 놀고 있음 | 4, 17 |

## 자주 묻는 질문

**Q. vLLM과 llama.cpp 중 무엇을 기준으로 보나요?**
예시는 vLLM이에요. 서버 GPU에서 가장 널리 쓰이고 PyTorch 위에 있어서 지도 전체를 지나가거든요. llama.cpp를 쓰면 PyTorch 층이 ggml로 바뀔 뿐, 런타임부터 아래는 같아요. 둘 중 하나만 알면 돼요.

**Q. 왜 AMD를 기준으로 하드웨어를 설명하나요?**
사용자 모드 스택(HIP, ROCclr, ROCr)과 커널 드라이버(amdgpu, KFD)가 모두 오픈소스이고, RDNA 백서·ISA 문서·GPUOpen 글이 하드웨어 동작을 꽤 자세히 공개해서예요. 개념은 NVIDIA에도 그대로 대응되고, 매 편 대응표로 나란히 둬요.

**Q. 그래픽 이야기(07편, 11편)가 LLM 시리즈에 왜 들어가나요?**
CP와 큐, "context"라는 말은 원래 그래픽 파이프라인에서 왔어요. compute는 그 일부(ACE 경로)를 쓰는 셈이라, 그래픽 쪽을 한 번 보면 compute 쪽 이름들이 왜 그렇게 붙었는지가 보여요. 바쁘면 건너뛰어도 돼요(그림 8).

**Q. 모바일 GPU도 다루나요?**
2편에서 RDNA 기반 모바일 GPU를 곁가지로 봐요. 구조는 같은 RDNA 계열이라 1~4편의 그림이 그대로 적용돼요.

## 추천 읽기 경로

![추천 읽기 경로](/assets/img/posts/2026-12-17-gpu-stack-00-series-map/fig08.jpg)

**그림 8.** HW가 약하다면 01부터 순서대로, LLM 추론이 먼저 궁금하면 지름길(00 → 01 → 02 → 04 → 10 → 13 → 14 → 17)로.

## 퀴즈

1. vLLM 대신 llama.cpp를 쓰면 그림 2에서 어떤 층이 바뀌나요? → PyTorch 층이 ggml로 바뀌어요. 커널 라이브러리는 ggml-cuda(ROCm에서는 HIP으로 컴파일)이고, 런타임부터 아래는 같아요.
2. AMD 스택에만 있고 NVIDIA에는 직접 대응이 없는 층은? → ROCclr(HIP·OpenCL 공통 런타임).
3. 지금 ROCt thunk(`libhsakmt`)는 어디에 들어 있나요? → ROCr와 합쳐져 `libhsa-runtime64` 안에.
4. 커널 launch 한 번에서 GPU에 "새 일이 있다"고 알리는 장치는? → 도어벨(큐의 write 포인터를 올린 뒤 GPU 레지스터에 쓰기).
5. 8B 모델을 INT4(파라미터당 0.5바이트)로 줄이면 3.35 TB/s GPU에서 배치 1 decode 상한은 대략? → 4 GB ÷ 3.35 TB/s ≈ 1.2 ms, 약 840 tok/s (KV cache와 이용률 제외).

## 정리

- GPU 스택은 **서빙 → 프레임워크 → 커널 라이브러리 → 런타임 → 사용자 모드 드라이버 → 커널 드라이버 → 하드웨어** 7개 층이에요. 서빙 프레임워크는 하나면 되고(vLLM 또는 llama.cpp), TensorRT-LLM은 층이 아니라 별도 엔진이에요.
- AMD: **vLLM → PyTorch(ROCm) → HIP runtime → ROCclr → ROCr(HSA runtime, ROCt thunk 포함, `libhsa-runtime64`) → KFD/amdgpu → GPU.**
- NVIDIA: **vLLM → PyTorch → 커널(cuBLAS, FlashAttention) → cudart → libcuda → nvidia 커널 모듈 → GPU.**
- 두 스택은 **커널 라이브러리부터** 갈라지고, 위 두 층은 같은 코드의 다른 빌드예요(ROCm PyTorch도 `torch.cuda`).
- 평소 커널 launch는 **사용자 모드 큐에 패킷을 쓰고 도어벨을 누르는 것**으로 끝나요. 커널 드라이버는 큐와 메모리를 만들 때 등장해요.
- LLM decode의 상한은 **HBM 대역폭**이에요. 그래서 메모리 계층(04), 행렬 유닛(13), LLM 관통(17)이 이 시리즈의 등뼈예요.

![0편 정리](/assets/img/posts/2026-12-17-gpu-stack-00-series-map/fig09.jpg)

**그림 9.** 0편 정리.

## 참고 (공개 자료)

- AMD ROCm, HIP 문서 — "Hardware implementation" (CP = CPF + CPC, ACE, DMA, SE/WGP 계층). <https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html>
- AMD ROCm, HIP 문서 — "AMD compute language runtimes (CLR)" (hipamd · opencl · rocclr 구성). <https://rocm.docs.amd.com/projects/HIP/en/latest/understand/amd_clr.html>
- AMD ROCm, ROCR-Runtime (현재 rocm-systems 저장소의 `projects/rocr-runtime`). <https://github.com/ROCm/rocm-systems>
- ROCT-Thunk-Interface 저장소 README (thunk가 ROCr로 합쳐졌다는 안내). <https://github.com/ROCm/ROCT-Thunk-Interface>
- openucx/ucx issue #10542 — "ROCm 6.3 no longer has libhsakmt" (배포판에서 `libhsakmt`가 `libhsa-runtime64`로 합쳐진 사례). <https://github.com/openucx/ucx/issues/10542>
- Linux kernel 문서 — "drm/amdgpu AMDgpu driver", "User Mode Queues". <https://docs.kernel.org/gpu/amdgpu/index.html>, <https://docs.kernel.org/gpu/amdgpu/userq.html>
- AMD, "RDNA Architecture" 백서 (WGP, SIMD32, wave32/64, LDS). <https://www.amd.com/system/files/documents/rdna-whitepaper.pdf>
- AMD GPUOpen, "Occupancy explained" (SIMD당 wave 슬롯, occupancy). <https://gpuopen.com/learn/occupancy-explained/>
- AMD GPUOpen, "Understanding GPU context rolls". <https://gpuopen.com/learn/understanding-gpu-context-rolls/>
- PyTorch 문서 — "HIP (ROCm) semantics" (ROCm 빌드에서 `torch.cuda` 재사용, `torch.version.hip`). <https://docs.pytorch.org/docs/stable/notes/hip.html>
- NVIDIA, CUDA C++ Programming Guide (SIMT, warp, 하드웨어 멀티스레딩). <https://docs.nvidia.com/cuda/cuda-programming-guide/>
- NVIDIA, CUDA Runtime API — "Difference between the driver and runtime APIs". <https://docs.nvidia.com/cuda/cuda-runtime-api/driver-vs-runtime-api.html>
- NVIDIA, open-gpu-kernel-modules (nvidia.ko, nvidia-uvm.ko 오픈소스 버전). <https://github.com/NVIDIA/open-gpu-kernel-modules>
- NVIDIA H100 제품 사양 (HBM 대역폭 3.35 TB/s, SXM). <https://www.nvidia.com/en-us/data-center/h100/>
- W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023. arXiv:[2309.06180](https://arxiv.org/abs/2309.06180)
- vLLM 소스 — `vllm/platforms/` (cuda.py, rocm.py 플랫폼 감지). <https://github.com/vllm-project/vllm/tree/main/vllm/platforms>
- llama.cpp 빌드 문서 (CUDA, HIP 백엔드). <https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md>
- NVIDIA TensorRT-LLM. <https://github.com/NVIDIA/TensorRT-LLM>

---

> **GPU HW→SW 스택 시리즈** · 0/17 · 이 글이 시리즈 지도이자 전체 목차예요.  
> → 다음: 1. GPU 하드웨어의 뼈대: CPU와 무엇이 다른가 (준비 중)
