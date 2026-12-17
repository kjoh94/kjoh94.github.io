---
layout: post
title: "GPU HW→SW 스택 2편 — SM vs CU vs WGP: warp·wave·SIMD 용어 정리와 Xclipse"
date: 2026-12-17 11:00:00 +0900
categories: [gpu, systems]
tags: [gpu, gpu-architecture, cuda, rocm, hip, warp, wavefront, simd, rdna, cdna, xclipse, 3brown, gpu-stack-series]
---

> **GPU HW→SW 스택 시리즈** · 2/17  
> ← 이전: [1. GPU 하드웨어의 뼈대: CPU와 무엇이 다른가](/blog/2026/12/17/gpu-stack-01-hardware-skeleton/) · → 다음: 3. SIMT와 실행 마스크: 갈라지는 if문을 GPU는 어떻게 처리하나 (준비 중)

> 이 글은 공개 자료(NVIDIA 아키텍처 기술 블로그·CUDA 문서, AMD RDNA 백서·ROCm HIP 문서·CDNA 3 백서·GPUOpen, LLVM AMDGPU 문서, 위키백과의 공개 사양표)만 사용했고, 어떤 회사의 공식 입장도 아닙니다. 숫자는 출처에 적힌 세대·제품 기준이에요.

> **처음이라면 이것만 기억하세요.** 모든 GPU의 연산 유닛은 같은 사다리로 되어 있어요. **레인**(곱하기·더하기 회로 하나) → **SIMD**(레인 16·32개가 같은 명령을 함께 실행하는 벡터 ALU) → **warp/wave**(명령 하나를 함께 실행하는 스레드 32·64개 묶음) → **연산 유닛**(SIMD 여러 개 + 스케줄러 + 레지스터 + 공유 메모리). NVIDIA는 연산 유닛을 **SM**이라 부르고 안을 **서브파티션 4개**로 나눠요. AMD RDNA는 **WGP = CU 2개 = SIMD32 4개**, CDNA는 **CU = SIMD16 4개**예요. **warp와 wave는 같은 개념**이고 크기만 32/64로 달라요. "CUDA core"와 "stream processor"는 **코어가 아니라 레인**이에요. Samsung Xclipse는 이 RDNA 구조를 WGP 3~8개 크기로 줄인 모바일 GPU예요.

선수 글: [1편 — GPU 하드웨어의 뼈대](/blog/2026/12/17/gpu-stack-01-hardware-skeleton/), [0편 — 시리즈 지도 6절 용어 대응표](/blog/2026/12/17/gpu-stack-00-series-map/)

NVIDIA 문서를 읽다가 AMD 문서로 넘어가면 같은 이야기를 하는데도 단어가 전부 달라요. SM 대신 CU, warp 대신 wavefront, CUDA core 대신 stream processor, shared memory 대신 LDS. 여기에 RDNA는 WGP라는 단어가 하나 더 있고, 모바일로 가면 Xclipse라는 이름까지 붙어요. 단어를 하나씩 외우면 금방 섞여요.

이 글은 반대로 가요. 먼저 **회사 이름을 다 지운 공통 모델**(레인 → SIMD → 스레드 묶음 → 연산 유닛)을 세우고(2절), 그 사다리 위에 NVIDIA SM(3절), AMD RDNA WGP(4절), AMD CDNA CU(5절)를 **같은 깊이로** 하나씩 올려요. 그다음 "코어 수" 세는 법(6절), warp와 wave의 차이가 코드에서 문제가 되는 곳(7절), 소프트웨어 계층(grid·block)이 하드웨어 어디에 올라가는지(8절)를 보고, 마지막으로 모바일 RDNA인 Xclipse(9절)를 봐요.

## 0. 비유로 먼저: 같은 회사 조직도, 다른 직함

![같은 조직도, 다른 직함](/assets/img/posts/2026-12-17-gpu-stack-02-sm-cu-wgp/fig01.jpg)

**그림 1.** 두 회사의 계층을 가운데 "공통 이름"으로 맞춘 표예요. 이 글 전체가 이 그림 하나를 설명해요.

두 회사가 똑같은 구조의 조직을 운영하는데, 한 회사는 "본부 → 팀 → 파트 → 조원"이라고 부르고 다른 회사는 "사업부 → 그룹 → 셀 → 멤버"라고 부른다고 생각해 보세요. 이름이 달라도 "결재 한 번에 몇 명이 움직이나", "한 팀이 쓰는 회의실은 몇 개인가"를 비교하면 구조가 맞아떨어져요.

GPU도 마찬가지예요. 비교할 때 볼 질문은 세 개면 돼요.

1. **명령 하나에 몇 개의 스레드가 움직이나?** → warp/wave 크기 (32 또는 64)
2. **한 사이클에 실제로 몇 개 레인이 계산하나?** → SIMD 폭 (16 또는 32)
3. **그런 SIMD가 연산 유닛 하나에 몇 개 있고, 무엇을 공유하나?** → SM/CU/WGP 구성

## 1. 이 글이 답하려는 질문

1. **warp와 wave는 같은 것인가?** 다르다면 무엇이 다른가?
2. **CUDA core 하나는 무엇인가?** AMD의 **stream processor**는?
3. NVIDIA **SM** 안에는 무엇이 몇 개 있나? **서브파티션**은 무엇인가?
4. RDNA에서 **CU와 WGP는 어떤 관계**인가? WGP 안의 SIMD는 몇 개이고 폭은?
5. CDNA의 CU는 RDNA의 CU와 어떻게 다른가?
6. warp 크기 차이는 **내 코드**에서 어디서 문제가 되나?
7. **Xclipse는 RDNA의 모바일판**인가?

## 2. 공통 모델 먼저: 레인 → SIMD → 스레드 묶음 → 연산 유닛

![공통 모델](/assets/img/posts/2026-12-17-gpu-stack-02-sm-cu-wgp/fig02.jpg)

**그림 2.** 위: 네 단계 사다리. 아래: 하드웨어 폭(SIMD)과 소프트웨어 묶음 크기(warp/wave)가 다를 때 여러 사이클에 나눠 실행하는 경우들.

회사 이름 없이 네 단어만 정해 둘게요.

### 2-1. 레인 (lane)

**곱하기·더하기를 하는 회로 하나**예요. 32비트 부동소수점 FMA(a×b+c) 하나를 한 사이클에 처리하는 ALU라고 생각하면 돼요. 레인은 스스로 명령을 가져오지 않아요. 명령은 위에서 내려오고, 레인은 **자기 몫의 데이터**(자기 레지스터)로 그 명령을 실행할 뿐이에요. NVIDIA는 이 레인 하나를 **CUDA core**, AMD는 **stream processor**라고 불러요.

### 2-2. SIMD (벡터 ALU)

레인 여러 개를 나란히 놓고 **같은 명령을 같은 사이클에** 실행하게 묶은 회로예요(Single Instruction, Multiple Data). 몇 개를 묶었는지가 **하드웨어 폭**이에요. 오늘날 GPU에서는 16 또는 32가 많아요.

### 2-3. 스레드 묶음: warp / wave

소프트웨어에서 본 묶음이에요. **프로그램 카운터(PC)를 하나 공유하고 명령 하나를 함께 실행하는 스레드 집합**이에요. NVIDIA는 **warp**(32 스레드), AMD는 **wavefront** 줄여서 **wave**(32 또는 64 스레드)라고 불러요. OpenCL·SYCL·Vulkan 같은 표준 API는 **subgroup**이라고 불러요. 묶음 안의 스레드는 각자 레지스터를 갖지만, 명령은 하나예요. if문이 갈리면 어떻게 되는지는 3편 주제예요.

### 2-4. 연산 유닛

SIMD 여러 개, 각 SIMD에 명령을 넣어 줄 **스케줄러**, 스레드별 값을 담는 **레지스터 파일**, 묶음끼리 데이터를 나누는 **공유 메모리**, 메모리 읽기·쓰기를 맡는 **load/store 유닛**을 한데 묶은 블록이에요. 이게 NVIDIA의 **SM**, AMD의 **CU**(RDNA에서는 두 개를 묶은 **WGP**)예요. 1편에서 본 것처럼 작업 분배기는 **thread block(workgroup)을 이 단위로** 나눠 줘요.

### 2-5. 폭 ≠ 묶음 크기일 때

헷갈림의 대부분은 **하드웨어 폭과 소프트웨어 묶음 크기를 같은 것으로 착각**해서 생겨요. 둘은 달라도 돼요.

```text
SIMD 폭 = 묶음 크기   → 명령 하나를 1 사이클에          (예: wave32 on SIMD32)
SIMD 폭 < 묶음 크기   → 명령 하나를 여러 사이클에 나눠  (예: wave64 on SIMD16 = 4 사이클)
```

폭이 좁아서 여러 사이클에 걸쳐 실행하더라도, 소프트웨어 입장에서는 "64개 스레드가 명령 하나를 함께 실행했다"로 보여요. 그래서 **warp/wave 크기는 프로그래밍 모델의 숫자**, **SIMD 폭은 하드웨어 구현의 숫자**로 따로 기억하면 돼요.

## 3. NVIDIA SM 해부

![NVIDIA SM 해부](/assets/img/posts/2026-12-17-gpu-stack-02-sm-cu-wgp/fig03.jpg)

**그림 3.** Hopper SM. 서브파티션 4개가 각자 warp 스케줄러와 레지스터 파일을 갖고, L1/shared memory는 함께 써요.

### 3-1. SM = 서브파티션 4개

NVIDIA는 Volta 이후 SM을 **서브파티션(processing block) 4개**로 나눠요. 서브파티션 하나가 사실상 작은 SIMD 프로세서 하나예요. Hopper(H100) 기준으로 서브파티션 하나에 이게 있어요.

| 구성 요소 | 서브파티션당 | SM당 (×4) | 하는 일 |
|---|---|---|---|
| warp 스케줄러 + 디스패치 | 1 | 4 | 매 사이클 준비된 warp 하나를 골라 명령 1개 발행 |
| 레지스터 파일 | 16,384 × 32비트 (64 KB) | 65,536개 (256 KB) | 스레드별 값 |
| FP32 레인 ("CUDA core") | 32 | 128 | 부동소수점 연산 |
| INT32 레인 | 16 | 64 | 정수·주소 계산 |
| FP64 레인 | 16 | 64 | 배정밀도 |
| Tensor Core (4세대) | 1 | 4 | 행렬 곱 타일 (13편) |
| LD/ST, SFU | 있음 | 있음 | 메모리 접근, exp·sin 같은 특수 함수 |

그리고 4개 서브파티션이 함께 쓰는 것이 **L1 데이터 캐시 / shared memory 256 KB**(그중 shared memory로 최대 228 KB)와 Hopper에서 추가된 **TMA**(Tensor Memory Accelerator, 큰 텐서 블록을 global ↔ shared로 비동기 복사하는 장치)예요.

### 3-2. warp가 서브파티션에 붙는 방식

warp는 SM에 올라갈 때 **서브파티션 하나에 배정**되고, 그 서브파티션의 스케줄러가 이 warp의 명령을 내보내요. 서브파티션 하나에 warp 여러 개가 올라가 있고(H100 기준 SM당 최대 64 warp, 즉 서브파티션당 최대 16 warp), 스케줄러는 매 사이클 **기다리는 중이 아닌 warp 하나**를 골라 명령을 하나 내보내요. 1편에서 본 "지연 가리기"가 일어나는 현장이 여기예요.

Hopper는 서브파티션당 FP32 레인이 32개라 **warp 하나의 FP32 명령이 한 사이클**에 들어가요. 반면 A100(Ampere GA100)은 서브파티션당 FP32 레인이 16개라 **warp 명령 하나를 2 사이클**에 나눠 실행해요. warp 크기는 둘 다 32로 같아요. 2-5절에서 말한 "폭 ≠ 묶음 크기"의 NVIDIA 쪽 예시예요.

### 3-3. SM 한 개의 한도 (compute capability 표)

CUDA Programming Guide의 compute capability 표는 SM 하나에 동시에 올릴 수 있는 한도를 공개해요. 이 숫자가 8편 occupancy 계산의 재료예요.

| 항목 | A100 (8.0) | H100 (9.0) | RTX 30·40 계열 (8.6 / 8.9) |
|---|---|---|---|
| warp 크기 | 32 | 32 | 32 |
| SM당 최대 warp | 64 | 64 | 48 |
| SM당 최대 스레드 | 2,048 | 2,048 | 1,536 |
| SM당 32비트 레지스터 | 65,536 | 65,536 | 65,536 |
| 스레드당 최대 레지스터 | 255 | 255 | 255 |
| SM당 최대 thread block | 32 | 32 | 16 / 24 |
| SM당 최대 shared memory | 164 KB | 228 KB | 100 KB |

간단한 예를 하나 들어 볼게요. 커널이 스레드당 레지스터 128개를 쓰면, warp 하나가 128 × 32 = 4,096개 레지스터를 써요. SM에 65,536개가 있으니 **동시에 올릴 수 있는 warp는 16개**뿐이에요(최대 64개 중 25%). 레지스터를 적게 쓸수록 더 많은 warp가 올라가고, 지연을 가릴 후보가 많아져요. 자세한 계산은 8편에서 해요.

## 4. AMD RDNA WGP 해부

![AMD RDNA WGP 해부](/assets/img/posts/2026-12-17-gpu-stack-02-sm-cu-wgp/fig04.jpg)

**그림 4.** RDNA WGP. CU 2개가 묶여 있고, CU 하나에 SIMD32가 2개, 각 SIMD32에 자기 스케줄러와 레지스터 파일이 있어요. LDS는 WGP 전체가 공유해요.

### 4-1. WGP = CU 2개 = SIMD32 4개

RDNA(Radeon RX 5000 이후 게이밍·워크스테이션 계열)의 기본 블록은 **WGP(Work Group Processor)** 예요. RDNA 백서 기준으로 구성은 이래요.

| 구성 요소 | SIMD32당 | CU당 (×2) | WGP당 (×4) | 하는 일 |
|---|---|---|---|---|
| 스케줄러 | 1 | 2 | 4 | 매 사이클 wave 하나를 골라 발행 |
| wave 슬롯 | 16 (RDNA 2·3), 20 (RDNA 1) | 32 | 64 | 동시에 올라가 있는 wave 수 |
| 벡터 레지스터(VGPR) | 128 KB (RDNA 3 상위 칩은 1.5배인 192 KB) | | | 레인별 값 |
| 벡터 ALU 레인 | 32 | 64 | 128 | "stream processor" |
| 스칼라 ALU(SALU) + SGPR | 있음 | | | wave 전체에 공통인 값(주소, 루프 카운터) |
| 행렬 명령 | WMMA (RDNA 3~) | | | AI 가속 (13편) |
| LDS (공유 메모리) | | | **128 KB** | workgroup 안 데이터 공유 |

NVIDIA와 다른 점 하나가 **스칼라 유닛**이에요. wave의 모든 레인이 같은 값을 쓰는 계산(커널 인자, 주소의 공통 부분, 루프 카운터)은 벡터 레지스터 32칸에 똑같은 값을 32번 들고 있을 필요가 없죠. AMD는 이런 값을 **SGPR(스칼라 레지스터)** 에 한 번만 두고 **SALU**로 계산해요. 컴파일러가 "이 값은 wave 전체에서 같다(uniform)"를 알아내면 스칼라 쪽으로 보내요(8편).

### 4-2. CU와 WGP의 관계: 두 가지 실행 모드

RDNA에서 CU는 여전히 존재하지만, 두 CU가 **명령 캐시·스칼라 캐시·LDS를 공유**하도록 묶인 게 WGP예요. 그래서 workgroup을 올리는 방식이 두 가지예요(LLVM AMDGPU 문서의 `cumode` 옵션).

- **WGP 모드(기본)**: workgroup의 wave들이 WGP 안의 **SIMD32 4개 전체**에 퍼질 수 있고, LDS 128 KB를 다 쓸 수 있어요.
- **CU 모드**: workgroup의 wave들이 **CU 하나(SIMD32 2개)** 에만 올라가요. 이전 GCN 세대와 비슷한 동작이에요.

그래서 "RDNA의 연산 유닛은 CU냐 WGP냐"라고 물으면, **스케줄링·LDS 공유 관점에서는 WGP**, **사양표의 개수 단위로는 CU**가 답이에요. 사양표에 "96 CU"라고 적힌 RX 7900 XTX는 WGP로는 48개예요.

### 4-3. wave32와 wave64

RDNA SIMD는 폭이 32라서 **wave32 명령은 1 사이클**에 들어가요. wave64도 지원하는데, 이때는 명령 하나를 **2 사이클**(32레인씩 두 번)에 나눠 실행해요. RDNA 3는 한 사이클에 명령 두 개를 내보내는 **dual-issue**(VOPD 명령)를 추가해서, 조건이 맞으면 wave64 명령도 한 사이클에 처리할 수 있어요. 그래픽 셰이더는 드라이버가 wave32/64를 고르고, **HIP compute 커널은 RDNA(gfx10 이상)에서 wave32만 지원**해요(HIP 문서).

### 4-4. 숫자 대비: SM과 WGP

| | NVIDIA SM (Hopper) | AMD WGP (RDNA 3) |
|---|---|---|
| 명령 발행 단위 | 서브파티션 4개 | SIMD32 4개 |
| 발행 단위당 FP32 레인 | 32 | 32 (dual-issue 시 최대 64) |
| 연산 유닛당 FP32 레인 | 128 | 128 (dual-issue 시 최대 256) |
| 스레드 묶음 | warp 32 | wave32 (그래픽은 wave64도) |
| 발행 단위당 최대 묶음 수 | 16 | 16 |
| 공유 메모리 | shared memory 최대 228 KB (L1과 합쳐 256 KB) | LDS 128 KB |
| 스칼라 전용 경로 | 없음 (uniform 값도 레인마다) | SALU + SGPR |
| 행렬 유닛 | Tensor Core (서브파티션당 1) | WMMA 명령 (벡터 ALU 경로) |

레인 수로 보면 **SM ≈ WGP**가 가장 가까운 짝이에요. 그래서 "SM 132개 vs CU 96개"처럼 SM과 CU를 직접 비교하면 반쪽짜리 비교가 돼요.

## 5. AMD CDNA CU 해부

![AMD CDNA CU](/assets/img/posts/2026-12-17-gpu-stack-02-sm-cu-wgp/fig05.jpg)

**그림 5.** CDNA(그리고 그 전신인 GCN) CU. SIMD16 4개가 wave64 명령 하나를 각자 4 사이클에 걸쳐 실행하고, 스케줄러는 매 사이클 SIMD 하나씩 돌아가며 명령을 넣어요.

데이터센터용 CDNA(MI100, MI200, MI300 계열)는 그래픽용 RDNA와 다른 길을 갔어요. GCN 시절의 CU 구조를 이어받아 **WGP가 없고 CU가 기본 단위**예요. ROCm HIP 문서 "Hardware implementation" 기준으로 보면 이래요.

| 구성 요소 | CDNA CU | 메모 |
|---|---|---|
| 벡터 SIMD | **4개**, 각 16레인 (CU당 64레인) | wave64 명령 하나를 **4 사이클**에 걸쳐 실행 |
| wave 슬롯 | SIMD당 최대 10개 (MI200은 8개), CU당 최대 40개 | 실제로는 레지스터·LDS가 먼저 한도에 걸림 |
| 벡터 레지스터 | VGPR + AGPR(누산용) 합계 CU당 최대 512 KB | AGPR은 행렬 연산 누산 결과용 |
| 스칼라 | SALU + SGPR (CU당 12.5 KiB) | RDNA와 같은 아이디어 |
| 행렬 유닛 | **Matrix Core** (MFMA 명령) | 예: `v_mfma_f32_16x16x4f16` (13편) |
| LDS | **64 KB** (CDNA 3) | RDNA WGP의 절반 |
| wave 크기 | **64** | HIP `warpSize` = 64 (gfx9 계열) |

### 5-1. 왜 4 사이클인가

SIMD16에 wave64를 넣으면 16레인씩 4번, 즉 4 사이클이 걸려요. 처음엔 "느리게 만든 것 아닌가" 싶지만, CU에 SIMD가 4개 있고 스케줄러가 **매 사이클 SIMD 하나씩 차례로** 명령을 넣기 때문에, 4 사이클 뒤 같은 SIMD로 돌아왔을 때 이전 명령이 막 끝나 있어요. 결과적으로 **SIMD 4개가 모두 매 사이클 바쁘고**, CU 전체로는 사이클마다 64레인이 일해요(그림 5 아래). 명령 사이의 짧은 의존성 지연도 이 4 사이클 리듬 안에서 자연스럽게 가려져요.

HIP 문서는 CDNA 3에서 이 파이프라인이 넓어졌다고도 설명하니, 세대별 세부 처리량은 각 세대 문서를 확인하는 게 안전해요. 다만 **프로그래밍 모델(wave64, CU 단위 스케줄링)은 같아요.**

### 5-2. RDNA CU와 CDNA CU 비교

| | RDNA CU | CDNA CU |
|---|---|---|
| 용도 | 그래픽·게이밍·워크스테이션 | 데이터센터 HPC·AI |
| SIMD | SIMD32 × 2 | SIMD16 × 4 |
| 기본 wave | wave32 (HIP) | wave64 |
| 묶음 단위 | WGP(CU 2개) | CU |
| LDS | WGP당 128 KB | CU당 64 KB (CDNA 3) |
| 행렬 | WMMA (RDNA 3~) | MFMA Matrix Core (MI100~) |
| 그래픽 고정 기능 | 있음 | 대부분 없음 |

같은 "CU"라는 이름이 **두 계열에서 내부가 다르다**는 점이 AMD 문서를 읽을 때 가장 큰 함정이에요. ROCm 문서에서 "CU"는 보통 CDNA 기준이고, GPUOpen(그래픽) 글에서는 RDNA 기준이에요.

## 6. "코어 수"는 레인 수: 세는 법도 다르다

![코어 수는 레인 수](/assets/img/posts/2026-12-17-gpu-stack-02-sm-cu-wgp/fig06.jpg)

**그림 6.** 공개 사양의 "코어" 수는 연산 유닛 수 × 유닛당 레인 수예요. 같은 칩도 dual-issue를 세느냐에 따라 숫자가 두 배가 돼요.

"CUDA core 16,896개"라는 말을 들으면 CPU 코어 16,896개를 떠올리기 쉬워요. 하지만 2절에서 본 대로 CUDA core는 **레인**이에요. 명령을 스스로 가져오지 못하고, 32개가 묶여서 warp 명령 하나를 실행할 뿐이에요.

```text
H100 SXM5      : SM 132개  × SM당 FP32 레인 128 = 16,896 "CUDA cores"
RX 7900 XTX    : CU 96개   × CU당 레인 64       =  6,144 "stream processors"
                 (dual-issue를 세면 CU당 128     = 12,288 "FP32 cores")
MI300X         : CU 304개  × CU당 레인 64       = 19,456 "stream processors"
Xclipse 950    : CU 16개   × CU당 레인 64       =  1,024 (WGP 8개)
```

CPU 코어에 해당하는 건 무엇일까요? "명령을 스스로 가져와 발행하는 단위"라는 기준이면 **NVIDIA 서브파티션, AMD SIMD**가 가장 가깝고, "독립된 캐시와 공유 메모리를 가진 블록"이라는 기준이면 **SM, CU/WGP**가 가까워요. 어느 쪽이든 "코어 1만 개"와는 거리가 멀어요.

그래서 칩을 비교할 때는 코어 수 대신 이런 숫자를 보는 게 좋아요.

- **피크 연산 성능(TFLOPS)** — 자료형별로(FP32, BF16, FP8). 행렬 유닛 수치와 벡터 수치를 구분할 것.
- **메모리 대역폭(TB/s)** — LLM decode에는 이게 먼저예요(1편 8절).
- **연산 유닛 수와 유닛당 공유 메모리·레지스터** — 커널이 얼마나 많은 warp/wave를 올릴 수 있는지(8편).

## 7. warp와 wave: 같은 개념, 코드에서 갈리는 곳

warp와 wave는 **같은 개념**이에요. 차이는 크기뿐이고, 이 크기 차이가 이식성 버그를 만들어요.

| 대상 | warp/wave 크기 | HIP `warpSize` |
|---|---|---|
| NVIDIA (모든 세대) | 32 | 32 |
| AMD RDNA (gfx10~) | wave32 (그래픽은 wave64도) | 32 |
| AMD CDNA·GCN (gfx9) | wave64 | 64 |

CUDA 코드를 HIP으로 옮기거나 한 코드를 두 회사 GPU에서 돌릴 때 흔히 걸리는 곳이에요.

```cpp
// ❌ 32를 하드코딩: CDNA(wave64)에서는 레인 절반만 쓰거나 결과가 틀림
int lane = threadIdx.x & 31;
int warp = threadIdx.x >> 5;
unsigned mask = __ballot_sync(0xffffffff, pred);   // 32비트 마스크 가정

// ✅ warpSize를 쓰고, 마스크는 64비트로
int lane = threadIdx.x % warpSize;
int warp = threadIdx.x / warpSize;
unsigned long long mask = __ballot(pred);          // HIP: 64비트 반환
```

HIP 문서가 강조하는 점은 세 가지예요.

1. **warpSize를 특정 값으로 가정하지 말 것.** NVIDIA는 32, AMD는 gfx9(CDNA)에서 64, gfx10 이상(RDNA)에서 32를 돌려줘요. 호스트 코드에서는 `hipDeviceGetAttribute(..., hipDeviceAttributeWarpSize, ...)`로 물어봐야 해요.
2. **ballot·activemask는 64비트**(`unsigned long long`)예요. 32비트 변수에 받으면 wave64의 위쪽 32레인 정보가 사라져요.
3. 32를 가정한 코드가 wave64 장치에서 **돌아가기는 해도 자원의 절반만 쓸** 수 있어요.

reduction, warp shuffle, 협력 로드(warp 단위로 데이터를 나눠 읽기) 같은 코드는 대부분 이 숫자에 기대고 있어요. FlashAttention이나 GEMM 라이브러리가 NVIDIA용과 AMD용으로 따로 튜닝되는 이유 중 하나예요(0편 3절).

## 8. 소프트웨어 계층은 하드웨어 어디에 올라가나

![소프트웨어 계층과 하드웨어](/assets/img/posts/2026-12-17-gpu-stack-02-sm-cu-wgp/fig07.jpg)

**그림 7.** grid는 칩 전체에, thread block(workgroup)은 연산 유닛 하나에, warp/wave는 SIMD 하나에, 스레드는 레인 하나에 올라가요.

프로그래밍 모델의 용어도 API마다 달라요. 한 표로 맞춰 둘게요.

| 개념 | CUDA | HIP | OpenCL | Vulkan / SPIR-V | 하드웨어 위치 |
|---|---|---|---|---|---|
| 커널 실행 전체 | grid | grid | NDRange | dispatch | 칩 전체 |
| 협력하는 스레드 묶음 | thread block (CTA) | block / workgroup | work-group | workgroup | **SM / CU (WGP 모드면 WGP)** |
| 명령을 함께 실행하는 묶음 | warp | warp (= wavefront) | sub-group | subgroup | **SIMD (서브파티션)** |
| 실행 단위 하나 | thread | thread | work-item | invocation | **레인** |
| 블록 안 공유 메모리 | shared memory | shared memory (= LDS) | local memory | shared (workgroup) memory | SM의 shared / WGP·CU의 LDS |

여기서 기억할 규칙은 하나예요. **thread block(workgroup) 하나는 연산 유닛 하나에 통째로 올라가요.** 그래서 shared memory/LDS와 `__syncthreads()` 같은 barrier를 block 안에서만 쓸 수 있어요. 블록이 여러 SM에 흩어지면 같은 shared memory를 볼 수 없으니까요. (예외로 CDNA에는 workgroup의 wave를 여러 CU에 나눠 올리는 `tgsplit` 모드가 있고, NVIDIA Hopper의 thread block cluster는 **여러 block**이 같은 GPC 안의 서로 다른 SM에서 shared memory를 주고받게 해요. 둘 다 특수한 경우예요.)

block이 크면 연산 유닛 하나에 몇 개 못 올라가고, 작으면 많이 올라가요. 그리고 block 안의 스레드는 warp/wave 단위로 잘려서 SIMD에 배정돼요. block 크기를 warp/wave 크기의 배수로 잡으라는 조언이 여기서 나와요(256 스레드 block = warp 8개 = wave64 4개).

## 9. 모바일로 간 RDNA: Samsung Xclipse

![모바일로 간 RDNA: Samsung Xclipse](/assets/img/posts/2026-12-17-gpu-stack-02-sm-cu-wgp/fig08.jpg)

**그림 8.** Xclipse 세대별 기반 아키텍처와 WGP 수. 같은 WGP 블록을 데스크톱보다 훨씬 적게 놓은 구성이에요.

Samsung은 2022년 Exynos 2200부터 AMD RDNA 그래픽 IP를 라이선스해 자사 모바일 SoC GPU를 만들고 있어요. 이름이 **Xclipse**예요. 질문에 먼저 답하면, **네, Xclipse는 RDNA 계열을 모바일용으로 맞춘 GPU**예요. 공개된 위키백과 Exynos 사양표 기준으로 정리하면 이래요.

| GPU | SoC | 기반 아키텍처 | WGP | CU | 레인 (stream processor) |
|---|---|---|---|---|---|
| Xclipse 920 | Exynos 2200 (2022) | RDNA 2 | 3 | 6 | 384 |
| Xclipse 940 | Exynos 2400 (2024) | RDNA 3 | 6 | 12 | 768 |
| Xclipse 950 | Exynos 2500 (2025) | RDNA 3 | 8 | 16 | 1,024 |
| Xclipse 960 | Exynos 2600 | RDNA 4 | 8 | 16 | 1,024 |

이 글의 그림 4가 그대로 적용돼요. WGP 안은 CU 2개, CU 안은 SIMD32 2개, LDS는 WGP 공유. 다른 점은 **규모와 메모리**예요.

- **규모**: 데스크톱 RX 7900 XTX가 WGP 48개인데 Xclipse는 3~8개예요. 같은 설계 블록을 몇 개 놓느냐의 차이예요. 레이 트레이싱 같은 RDNA 기능도 모바일로 함께 왔어요.
- **메모리**: 전용 GDDR이 없고 CPU·NPU와 함께 쓰는 **LPDDR5/5X**예요. 사양표 기준 대역폭은 수십 GB/s(예: Exynos 2400 68.2 GB/s, Exynos 2600 85.3 GB/s)로, 데스크톱 GPU(960 GB/s)보다 10배 이상 작아요. 1편에서 본 "메모리가 상한" 이야기가 모바일에서 훨씬 강하게 작동해요.
- **소프트웨어 경로**: Android에서는 Vulkan(그리고 OpenGL ES) 같은 그래픽·compute API로 써요. ROCm/HIP 지원 목록에 있는 GPU가 아니라서, 0편의 ROCm 스택(HIP → ROCr → KFD) 대신 Vulkan 드라이버 경로를 타요. 하드웨어 개념(WGP, wave, LDS)은 같고, Vulkan에서는 wave를 **subgroup**이라고 불러요.

세부 구성(클럭, 캐시 크기 등)은 Samsung이 모두 공개하지 않았고 위 표도 위키백과 정리 기준이라, 정확한 값이 필요하면 해당 SoC의 공식 발표를 함께 확인하세요.

다른 모바일 GPU도 짧게 언급하면, **Arm Mali/Immortalis**와 **Qualcomm Adreno** 역시 "스레드를 묶어 SIMD로 실행하고, 여러 묶음을 번갈아 돌려 지연을 가린다"는 같은 원리를 써요. 묶음 크기와 내부 구성은 회사마다 공개 수준이 달라서 이 시리즈에서는 깊게 다루지 않아요.

## 흔한 오해 다섯 가지

| 오해 | 실제 | 다루는 편 |
|---|---|---|
| "warp와 wave는 다른 개념이다" | 같은 개념(PC 하나를 공유하는 스레드 묶음). 크기만 32/64 | 2 |
| "CUDA core 1만 개 = 코어 1만 개" | 레인 1만 개. 명령 발행 단위는 서브파티션·SIMD | 2 |
| "AMD CU는 다 같다" | RDNA CU(SIMD32 × 2, wave32)와 CDNA CU(SIMD16 × 4, wave64)는 내부가 다름 | 2 |
| "SM 132개 vs CU 96개면 NVIDIA가 1.4배 크다" | 레인 수로는 SM ≈ WGP(CU 2개). CU와 SM을 직접 비교하면 반쪽 비교 | 2 |
| "wave64는 SIMD 폭이 64라는 뜻이다" | 묶음 크기일 뿐. SIMD16이면 4 사이클, SIMD32면 2 사이클에 나눠 실행 | 2, 9 |

## 자주 묻는 질문

**Q. 서브파티션과 AMD SIMD를 정말 1:1로 봐도 되나요?**
"warp/wave를 받아서 매 사이클 명령을 발행하는 단위"라는 점에서 가장 가까운 짝이에요. 다만 NVIDIA 서브파티션에는 Tensor Core가 하나씩 붙어 있고, AMD SIMD에는 스칼라 경로(SALU)가 따로 있는 식으로 세부는 달라요.

**Q. 왜 AMD는 RDNA와 CDNA로 나눴나요?**
그래픽은 픽셀·버텍스처럼 작고 분기가 많은 일을 짧은 지연으로 처리해야 해서 wave32와 넓은 SIMD가 유리하고, 데이터센터 HPC·AI는 큰 행렬을 오래 처리해서 wave64와 큰 행렬 유닛, 많은 레지스터가 유리해요. 용도가 달라 설계를 나눈 거예요. NVIDIA도 같은 이름(SM)을 쓰지만 데이터센터 칩(GH100)과 게이밍 칩은 SM당 자원과 한도가 달라요(3-3절 표).

**Q. "SM당 최대 warp 64"는 항상 64개가 올라간다는 뜻인가요?**
아니요, 상한이에요. 실제 개수는 커널이 쓰는 레지스터 수, shared memory/LDS 크기, block 크기 중 가장 먼저 바닥나는 자원이 정해요. 이게 occupancy이고 8편 주제예요.

**Q. HIP 코드는 RDNA에서 wave64로 돌릴 수 없나요?**
HIP 문서 기준으로 gfx10 이상(RDNA)에서는 warpSize 64를 지원하지 않아요. 컴파일러(LLVM)에는 wave64 옵션이 있지만 HIP 프로그래밍 모델에서는 RDNA를 wave32로 봐요.

**Q. Tensor Core나 Matrix Core도 레인으로 세나요?**
아니요. 행렬 유닛은 "CUDA core·stream processor" 숫자에 들어가지 않아요. 행렬 유닛은 warp/wave 전체가 함께 하나의 타일 연산(D = A×B + C)을 발행하는 별도 경로예요(13편).

## 퀴즈

1. warp와 wave의 공통점과 차이점은? → 둘 다 PC 하나를 공유하고 명령 하나를 함께 실행하는 스레드 묶음. 크기가 NVIDIA 32, AMD RDNA 32(그래픽은 64도), CDNA 64.
2. Hopper SM 하나의 FP32 레인 수와 서브파티션 수는? → 128개, 서브파티션 4개(각 32레인).
3. RDNA WGP 하나에 SIMD32는 몇 개? CU는? → SIMD32 4개, CU 2개.
4. CDNA CU에서 wave64 명령 하나가 SIMD 하나에서 몇 사이클 걸리나요? → SIMD16이라 4 사이클.
5. RX 7900 XTX의 "6,144"와 "12,288" 두 숫자는 왜 다른가요? → 96 CU × 64레인 = 6,144, dual-issue로 CU당 128로 세면 12,288.
6. 스레드당 레지스터 64개를 쓰는 커널은 H100 SM에 warp를 최대 몇 개 올릴 수 있나요(레지스터만 고려)? → 64 × 32 = 2,048개/warp, 65,536 ÷ 2,048 = 32 warp.
7. HIP에서 `__ballot`의 반환형은? → `unsigned long long`(64비트).
8. Xclipse 940의 기반 아키텍처와 WGP 수는? → RDNA 3, WGP 6개(CU 12개, 레인 768개).

## 정리

![2편 정리](/assets/img/posts/2026-12-17-gpu-stack-02-sm-cu-wgp/fig09.jpg)

**그림 9.** 2편 정리.

- 모든 GPU 연산 유닛은 **레인 → SIMD → warp/wave → 연산 유닛** 사다리예요. **SIMD 폭(하드웨어)** 과 **warp/wave 크기(프로그래밍 모델)** 를 구분하면 용어가 다 풀려요.
- **NVIDIA SM** = 서브파티션 4개(각 warp 스케줄러, 레지스터 64 KB, FP32 32레인, Tensor Core 1개) + 공유 L1/shared memory 256 KB. warp 32. H100 SM당 최대 64 warp.
- **AMD RDNA WGP** = CU 2개 = SIMD32 4개 + LDS 128 KB. wave32(그래픽은 wave64도), SIMD당 wave 슬롯 16개. 스칼라 경로(SALU·SGPR)가 따로 있어요.
- **AMD CDNA CU** = SIMD16 4개, wave64를 4 사이클에, Matrix Core(MFMA), LDS 64 KB. 같은 "CU"라도 RDNA와 내부가 달라요.
- **"CUDA core"·"stream processor"는 레인**이에요. 레인 수로는 **SM ≈ WGP**가 짝이에요.
- 코드에서는 **warpSize를 32로 하드코딩하지 말고**, AMD의 ballot 마스크는 **64비트**라는 점을 기억하세요.
- **Xclipse**는 RDNA 2/3/4 기반 모바일 GPU로, WGP 3~8개에 LPDDR을 CPU와 함께 써요. 구조는 이 글의 그림 4 그대로예요.

다음 3편에서는 warp/wave 안의 32~64개 스레드가 if문에서 서로 다른 길로 갈 때 무슨 일이 일어나는지, **실행 마스크(EXEC)와 divergence**를 봐요.

## 참고 (공개 자료)

- NVIDIA Technical Blog, "NVIDIA Hopper Architecture In-Depth" (H100 SM: FP32 128·INT32 64·FP64 64·Tensor Core 4, L1/shared 256 KB, TMA, thread block cluster). <https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/>
- NVIDIA Technical Blog, "NVIDIA Ampere Architecture In-Depth" (A100 SM: FP32 64, 192 KB L1/shared). <https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/>
- NVIDIA, CUDA C++ Programming Guide — compute capability별 기술 사양(SM당 최대 warp·스레드·레지스터·shared memory, warp 크기). <https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- AMD, "RDNA Architecture" 백서 (WGP = CU 2개, SIMD32, wave32/wave64, LDS 공유). <https://www.amd.com/system/files/documents/rdna-whitepaper.pdf>
- AMD GPUOpen, "Occupancy explained" (SIMD당 wave 슬롯: RDNA 1 20개, RDNA 2·3 16개, VGPR 한도 예시). <https://gpuopen.com/learn/occupancy-explained/>
- AMD ROCm, HIP 문서 — "Hardware implementation" (CDNA CU: SIMD 4개×16레인, wave64 4 사이클, wave 슬롯, SGPR 12.5 KiB, VGPR+AGPR 512 KiB, MFMA, LDS 뱅크). <https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html>
- AMD ROCm, HIP 문서 — "HIP C++ language extensions" (`warpSize`: NVIDIA 32, gfx9 64, gfx10+ 32, `__ballot` 64비트 반환). <https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html>
- LLVM, "User Guide for AMDGPU Backend" (`cumode` WGP/CU 실행 모드, `wavefrontsize64`, `tgsplit`). <https://llvm.org/docs/AMDGPUUsage.html>
- AMD, "AMD CDNA 3 Architecture" 백서 (CU의 LDS 64 KB, XCD 구성). <https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf>
- Wikipedia, "RDNA 3" (dual-issue, WMMA, RX 7900 XTX 96 CU·6,144/12,288). <https://en.wikipedia.org/wiki/RDNA_3>
- Wikipedia, "Exynos" (Xclipse 920/940/950/960의 기반 아키텍처·WGP·레인 수·메모리 대역폭). <https://en.wikipedia.org/wiki/Exynos>

---

> **GPU HW→SW 스택 시리즈** · 2/17  
> ← 이전: [1. GPU 하드웨어의 뼈대: CPU와 무엇이 다른가](/blog/2026/12/17/gpu-stack-01-hardware-skeleton/) · → 다음: 3. SIMT와 실행 마스크: 갈라지는 if문을 GPU는 어떻게 처리하나 (준비 중)
