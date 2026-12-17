---
layout: post
title: "GPU HW→SW 스택 1편 — GPU 하드웨어의 뼈대: CPU와 무엇이 다른가"
date: 2026-12-17 10:00:00 +0900
categories: [gpu, systems]
tags: [gpu, gpu-architecture, cuda, rocm, hopper, rdna, cdna, dma, 3brown, gpu-stack-series]
---

> **GPU HW→SW 스택 시리즈** · 1/17  
> ← 이전: [0. 시리즈 지도: vLLM에서 GPU 실리콘까지](/blog/2026/12/17/gpu-stack-00-series-map/) · → 다음: [2. SM vs CU vs WGP: warp·wave·SIMD 용어 정리와 Xclipse](/blog/2026/12/17/gpu-stack-02-sm-cu-wgp/)

> 이 글은 공개 자료(NVIDIA 아키텍처 백서·기술 블로그·CUDA 문서, AMD ROCm·HIP 문서·CDNA 3 백서·GPUOpen, 위키백과의 공개 사양표)만 사용했고, 어떤 회사의 공식 입장도 아닙니다. 숫자는 출처에 적힌 제품 기준이며, 세대·제품마다 달라질 수 있어요.

> **처음이라면 이것만 기억하세요.** CPU는 명령 하나를 **빨리** 끝내려고 실리콘을 제어 회로와 큰 캐시에 쓰고, GPU는 일을 **많이** 끝내려고 실리콘을 연산 회로와 레지스터에 써요. 메모리를 기다리는 시간을 CPU는 **줄이고**, GPU는 수천 개 스레드를 번갈아 돌려 **가려요**. 어느 회사 GPU든 칩은 **호스트 인터페이스 → 명령 프런트엔드 → 작업 분배기 → 연산 유닛 묶음 → L2 → 메모리 컨트롤러** 순서로 되어 있고, 옆에 **복사 전용 DMA 엔진**이 붙어 있어요. NVIDIA는 이걸 GPC·TPC·SM이라 부르고, AMD는 CP·ACE·SE·WGP/CU라고 불러요. 이름이 다를 뿐 뼈대는 같아요.

선수 글: [0편 — 시리즈 지도](/blog/2026/12/17/gpu-stack-00-series-map/), [온디바이스 LLM 1장 — Roofline과 메모리 대역폭](/blog/2026/11/16/ondevice-llm-01-roofline-bandwidth/)

CUDA나 HIP 커널을 짜 본 적이 있다면 `<<<grid, block>>>`으로 수만 개의 스레드를 띄우는 건 익숙할 거예요. 그런데 "그 스레드들이 칩의 **어느 블록**에서 돌고, 누가 그걸 나눠 주고, 메모리 복사는 누가 하나?"라고 물으면 답이 흐려지기 쉬워요. 소프트웨어 개념(grid, block, stream)은 알지만 그 아래 **하드웨어 블록**은 그림으로 본 적이 없어서예요.

이 글은 그 그림을 처음부터 그려요. 회로를 몰라도 되게, **"칩을 위에서 내려다본 블록도"** 수준에서 시작해요. 먼저 CPU와 GPU가 왜 이렇게 다르게 생겼는지 이유를 잡고(1~2절), 제조사를 지운 공통 블록도를 그린 다음(3절), 같은 블록도를 **NVIDIA와 AMD로 나란히** 다시 읽어요(4~5절). 그다음 칩 위를 흐르는 **명령과 데이터의 두 경로**(6절), **복사 전용 엔진**(7절), 숫자로 보는 감각(8절), 모바일 GPU(9절) 순서로 가요.

## 0. 비유로 먼저: 레스토랑 주방과 급식 센터

![CPU와 GPU는 실리콘을 다르게 쓴다](/assets/img/posts/2026-12-17-gpu-stack-01-hardware-skeleton/fig01.jpg)

**그림 1.** 같은 면적의 실리콘을 CPU는 "똑똑한 코어 몇 개 + 큰 캐시"에, GPU는 "단순한 연산 유닛 수백 개"에 써요. 노란 부분이 제어 회로, 민트 부분이 연산 회로예요.

두 종류의 주방을 떠올려 보세요.

- **CPU는 고급 레스토랑 주방**이에요. 셰프가 몇 명뿐이지만 한 사람 한 사람이 아주 노련해요. 주문이 들어오면 순서를 바꿔 가며(비순차 실행) 동시에 여러 요리를 준비하고, 다음 주문을 미리 짐작하고(분기 예측), 자주 쓰는 재료는 손닿는 곳에 쌓아 둬요(큰 캐시). 목표는 **손님 한 명의 요리가 최대한 빨리 나오는 것**, 즉 **지연(latency)** 을 줄이는 거예요.
- **GPU는 급식 센터**예요. 조리사가 수백 명이고 다들 단순한 일을 해요. 같은 레시피를 수백 명이 **한꺼번에** 따라 하고, 재료가 늦게 오면 그 줄은 잠깐 쉬고 옆 줄이 먼저 조리해요. 목표는 **한 시간에 나가는 식판 수**, 즉 **처리량(throughput)** 이에요. 식판 하나가 나오는 시간은 레스토랑보다 느려도 상관없어요.

이 비유에서 앞으로 계속 쓸 대응을 정리해 둘게요.

| 주방 비유 | GPU 하드웨어 | 이 시리즈에서 |
|---|---|---|
| 주문서 접수 창구 | 호스트 인터페이스 + **명령 프런트엔드** (AMD CP, NVIDIA 호스트/프런트엔드) | 1편, 7편, 10편 |
| 조리 반 배정 담당 | **작업 분배기** (AMD ACE·SPI, NVIDIA GigaThread 엔진) | 1편, 8편 |
| 조리 반(여러 조) | **연산 유닛 묶음** (NVIDIA GPC·TPC, AMD SE·SA) | 1편, 2편 |
| 조리대 한 개 | **연산 유닛** (NVIDIA SM, AMD CU/WGP) | 2편 |
| 같은 동작을 하는 조리사 한 줄 | **warp / wave** (32 또는 64 스레드) | 2편, 3편 |
| 공용 냉장고 | **L2 캐시** | 4편 |
| 식자재 창고 + 트럭 | **메모리 컨트롤러 + HBM/GDDR** | 4편 |
| 식자재 배달 전담 직원 | **DMA / copy 엔진** | 1편 |

## 1. 이 글이 답하려는 질문

1. GPU는 왜 제어 회로보다 **연산 회로**에 면적을 쓰나? 그 대신 무엇을 포기했나?
2. CPU가 보낸 명령은 GPU의 **어느 블록**이 처음 받나?
3. 칩 전체를 큰 블록으로 나누면 몇 칸이고, NVIDIA와 AMD는 각 칸을 뭐라고 부르나?
4. GPU 메모리로의 **복사는 누가** 하나? 계산과 복사는 어떻게 겹치나?
5. "TFLOPS가 크다"와 "LLM이 빠르다"는 왜 다른 이야기인가?

## 2. CPU와 GPU: 설계 목표가 다르다

### 2-1. 지연을 줄이는 CPU

CPU 코어 하나는 **명령 한 줄을 최대한 빨리** 끝내도록 만들어졌어요. 그러려고 이런 회로를 크게 넣어요.

- **비순차 실행(out-of-order)**: 앞 명령이 메모리를 기다리면, 그 결과가 필요 없는 뒤 명령을 먼저 실행해요. 수백 개 명령을 들고 다니며 순서를 재배치하는 큰 회로가 필요해요.
- **분기 예측**: if문의 결과를 미리 짐작해서 다음 명령을 가져와요. 틀리면 되돌려요.
- **큰 캐시 계층**: L1·L2·L3를 합쳐 수십 MB. 메모리에서 가져올 일을 애초에 줄여요.
- **높은 클럭**: 한 명령의 시간을 직접 줄여요.

이 회로들은 전부 **"한 스레드의 지연을 줄이는"** 장치예요. 대신 면적과 전력을 많이 먹어서, 코어 수는 수 개에서 수십 개(서버용은 백여 개)에 머물러요.

### 2-2. 지연을 가리는 GPU

![지연을 줄이는 CPU, 지연을 가리는 GPU](/assets/img/posts/2026-12-17-gpu-stack-01-hardware-skeleton/fig02.jpg)

**그림 2.** 메모리 읽기가 수백 사이클 걸릴 때. CPU는 그동안 기다리거나(빨간 칸) 캐시·예측으로 미스를 줄이려 하고, GPU는 기다리는 묶음 대신 준비된 다른 묶음을 실행해서 실행 유닛을 계속 채워요.

GPU는 반대로 생각해요. **"메모리 지연은 어차피 길다. 그 시간에 할 다른 일을 잔뜩 쌓아 두자."** 그래서 이렇게 만들어요.

- **스레드를 묶어서 같이 실행**해요. 32개(또는 64개) 스레드가 한 명령을 함께 실행하니, 명령을 가져오고 해석하는 제어 회로 하나로 32~64개 연산을 돌려요. 이 묶음이 NVIDIA의 **warp**, AMD의 **wave(wavefront)** 예요(2편).
- **수많은 묶음을 칩 안에 동시에 올려 둬요.** 각 묶음의 프로그램 카운터와 레지스터가 칩 안에 따로 있어서, 한 묶음이 메모리를 기다리면 **다음 사이클에 다른 묶음을 바로** 실행해요. 전환에 저장·복원이 없으니 비용이 거의 0이에요(9편).
- 그래서 **레지스터 파일이 아주 커요.** 예를 들어 NVIDIA H100의 SM 하나는 32비트 레지스터 65,536개(256 KB)를 갖고 있고, SM 132개를 합치면 레지스터만 약 33 MB예요. 칩 전체 L2(50 MB)와 비슷한 규모예요.
- 비순차 실행, 정교한 분기 예측 같은 "한 스레드를 빠르게" 하는 회로는 **거의 없거나 작아요.** 스레드 하나만 놓고 보면 GPU는 느린 프로세서예요.

AMD의 HIP 문서도 같은 말을 해요. CPU는 명령 흐름 제어, 분기 예측, 복잡한 캐시 계층에 실리콘을 많이 쓰지만, **GPU는 다이 면적의 대부분을 연산 파이프라인에** 쓴다고요. 이게 그림 1의 노란 칸(제어)과 민트 칸(연산) 비율 차이예요.

### 2-3. 대가: 일이 충분히 많아야 한다

이 설계에는 조건이 붙어요. **동시에 올려 둘 일이 충분해야** 지연이 가려져요. 이걸 숫자로 보는 간단한 공식이 리틀의 법칙이에요.

```text
기다리는 동안 처리 중이어야 할 요청 수  =  처리량 × 지연

예) 메모리 대역폭을 다 쓰려면
    (초당 바이트) × (한 번 읽는 데 걸리는 시간) 만큼의 읽기가
    항상 "날아가는 중(in flight)"이어야 한다
```

지연이 수백 ns이고 대역폭이 TB/s 단위면, 수 MB어치 읽기가 항상 날아가고 있어야 해요. 스레드 하나가 들고 있을 수 있는 요청은 몇 개 안 되니, 결국 **수만 개 스레드가 동시에 살아 있어야** 대역폭을 채울 수 있어요. GPU 프로그래밍에서 "블록을 충분히 많이 띄워라", "occupancy를 확인하라"는 말이 나오는 이유가 이거예요(8편).

반대로 말하면, **일이 적으면 GPU는 손해**예요. 행렬 하나가 작거나, 배치가 1이거나, 커널이 너무 짧으면 연산 유닛 대부분이 놀아요. LLM decode가 GPU에서 까다로운 이유 중 하나예요(17편).

| | CPU 코어 | GPU (연산 유닛 하나 / 칩 전체) |
|---|---|---|
| 설계 목표 | 한 스레드의 **지연** 최소화 | 전체 **처리량** 최대화 |
| 메모리 지연 대처 | 큰 캐시·예측·비순차 실행으로 **줄이기** | 많은 warp/wave를 번갈아 실행해 **가리기** |
| 동시에 살아 있는 스레드 | 코어당 1~2개 (SMT) | SM당 최대 2,048개 (H100·A100), 칩 전체 수십만 개 |
| 명령 하나가 하는 연산 | 1개 (SIMD 명령이면 수~수십 개) | 32~64개 (warp/wave 전체) |
| 레지스터 | 코어당 수 KB 수준 | SM/CU당 수백 KB |
| 잘하는 일 | 분기 많고 순차적인 로직, OS | 같은 연산을 큰 데이터에 반복 (행렬, 픽셀) |

## 3. 제조사를 지운 GPU 블록도

![제조사를 지운 GPU 블록도](/assets/img/posts/2026-12-17-gpu-stack-01-hardware-skeleton/fig03.jpg)

**그림 3.** 어느 회사 GPU든 갖고 있는 큰 블록. 이름은 회사마다 다르지만 역할은 같아요.

GPU 칩을 큰 칸으로 나누면 대략 이렇게 돼요. 위에서 아래로, **명령이 들어오는 순서**대로 읽으면 돼요.

1. **호스트 인터페이스**: CPU와 연결되는 문이에요. 보통 PCIe이고, CPU가 GPU 레지스터를 쓰거나(도어벨), GPU가 시스템 메모리를 읽는(명령 버퍼, 데이터) 통로예요.
2. **명령 프런트엔드**: 드라이버가 메모리에 써 둔 **명령 패킷**을 읽어 와 해석하는 블록이에요. "이 커널을 이 크기로 실행하라", "이 신호를 기다려라", "캐시를 비워라" 같은 명령을 받아요. 안에는 작은 **마이크로컨트롤러(펌웨어로 동작)** 가 있어요.
3. **작업 분배기**: 커널 하나를 블록(workgroup) 단위로 쪼개서, 자원(레지스터, 공유 메모리, 슬롯)이 남는 연산 유닛에 나눠 줘요.
4. **연산 클러스터 × N**: 연산 유닛(SM, CU)을 여러 개 묶은 단위예요. 묶는 이유는 **공유 자원**(래스터라이저 같은 그래픽 고정 기능, 일부 캐시) 때문이고, 같은 설계를 클러스터 수만 바꿔 큰 칩·작은 칩을 만들 수 있어서예요.
5. **L2 캐시**: 모든 연산 유닛이 공유하는 마지막 단계 캐시예요. 여러 **슬라이스**로 나뉘어 메모리 컨트롤러 옆에 붙어 있어요.
6. **메모리 컨트롤러 + DRAM**: 데이터센터 GPU는 HBM, 게이밍 GPU는 GDDR, 모바일 GPU는 CPU와 함께 쓰는 LPDDR이에요.
7. **DMA / copy 엔진**: 연산 유닛을 쓰지 않고 메모리 복사만 하는 전용 블록이에요(7절).
8. 그 밖에: GPU끼리 잇는 **칩 간 연결**(NVLink, Infinity Fabric), 그래픽 **고정 기능**(래스터라이저, 텍스처, ROP), 비디오 코덱, 디스플레이 엔진, 전원·클럭을 관리하는 마이크로컨트롤러.

텍스트로 한 번 더 그리면 이래요.

```text
 CPU ──PCIe──▶ [호스트 인터페이스]
                    │ (도어벨, 명령 버퍼 읽기)
                    ▼
              [명령 프런트엔드]  ← 펌웨어가 도는 작은 프로세서
                    │ (커널 dispatch 패킷)
                    ▼
              [작업 분배기]  ── 블록/workgroup 단위로 쪼개 배분
          ┌─────────┼─────────┬─────────┐
          ▼         ▼         ▼         ▼
     [클러스터] [클러스터] [클러스터] [클러스터]   ← 각각 SM/CU 여러 개
          └─────────┴────┬────┴─────────┘
                         ▼
                   [L2 캐시 슬라이스들]
                         ▼
                [메모리 컨트롤러들] ── HBM / GDDR / LPDDR
   [DMA·copy 엔진] ──── 호스트 메모리 ↔ GPU 메모리 복사 (연산 유닛과 별도)
```

이제 같은 그림을 두 회사의 이름으로 다시 읽어 볼게요. 두 회사 모두 **공개 자료에 나온 만큼만** 써요.

## 4. NVIDIA로 읽기: GPC → TPC → SM

![NVIDIA로 보기: GH100의 계층](/assets/img/posts/2026-12-17-gpu-stack-01-hardware-skeleton/fig04.jpg)

**그림 4.** NVIDIA Hopper 아키텍처 글에 공개된 GH100(H100의 칩) 구성. 풀 칩 기준 GPC 8개, GPC당 TPC 9개, TPC당 SM 2개예요.

### 4-1. 계층과 숫자

NVIDIA는 데이터센터 칩 구성을 아키텍처 백서와 기술 블로그에 꽤 자세히 공개해요. Hopper(H100) 기준으로 보면 이래요.

| 단계 | 이름 | GH100 풀 칩 | H100 SXM5 (제품) |
|---|---|---|---|
| 클러스터 | **GPC** (Graphics Processing Cluster) | 8 | 8 |
| 중간 묶음 | **TPC** (Texture Processing Cluster), SM 2개씩 | 72 (GPC당 9) | 66 |
| 연산 유닛 | **SM** (Streaming Multiprocessor) | 144 | 132 |
| FP32 레인 ("CUDA core") | SM당 128 | 18,432 | 16,896 |
| Tensor Core (4세대) | SM당 4 | 576 | 528 |
| L2 캐시 | | 60 MB | 50 MB |
| 메모리 | 512비트 컨트롤러 | 12개, HBM 6 스택 | 10개, HBM3 5 스택, 80 GB |

풀 칩과 제품의 숫자가 다른 이유는 **수율** 때문이에요. 큰 칩은 제조 결함이 생기기 쉬워서, 일부 SM이나 메모리 컨트롤러를 꺼 둔 채로 팔아요. AMD도 똑같이 해요(5절의 MI300X는 XCD마다 CU 40개 중 38개만 켜요).

- **GPC**는 단순한 폴더가 아니에요. 그래픽용 래스터 엔진 같은 공유 자원이 GPC 단위로 있고, Hopper부터는 **thread block cluster**라는 기능으로 같은 GPC 안의 SM들이 서로의 shared memory를 직접 읽고 쓸 수 있어요(distributed shared memory). 즉 GPC는 "가까운 SM끼리 협업할 수 있는 범위"이기도 해요.
- **TPC**는 SM 2개와 텍스처 관련 자원을 묶은 단위예요. compute 관점에서는 크게 신경 쓸 일이 없어요.
- **SM**이 실제 계산 단위예요. SM 안은 **서브파티션(processing block) 4개**로 나뉘고, 각 서브파티션에 warp 스케줄러, 레지스터 파일(64 KB), FP32 레인 32개, Tensor Core 1개가 있어요. SM 4개 서브파티션이 L1/shared memory(256 KB)를 함께 써요. SM 내부는 2편에서 열어요.

### 4-2. 앞단: 호스트 인터페이스와 GigaThread 엔진

NVIDIA는 앞단(명령 처리부)의 내부 구조를 AMD만큼 자세히 공개하지 않아요. 공개 자료로 말할 수 있는 건 이 정도예요.

- **호스트 인터페이스 / 프런트엔드**: 드라이버가 메모리에 쓴 명령 스트림(NVIDIA 오픈소스 문서와 커널 모듈에서는 **pushbuffer**와 그 위치를 담은 **GPFIFO** 항목으로 불러요)을 읽어 와요. 채널마다 도어벨이 있어서 사용자 공간에서 새 작업을 알릴 수 있어요(10편).
- **GigaThread 엔진**: NVIDIA 아키텍처 백서(Fermi 이후 여러 세대)의 블록도에 나오는 이름이에요. 커널의 **thread block을 SM에 배분**하는 전역 스케줄러예요. 내부 구현은 공개되지 않았어요.
- **copy engine**: 복사 전용 DMA 블록이에요(7절).

### 4-3. 세대별로 무엇이 바뀌었나

| 세대 (데이터센터 칩) | SM 수 (제품) | SM당 L1/shared | L2 | 메모리 대역폭 |
|---|---|---|---|---|
| Ampere A100 (40GB) | 108 | 192 KB | 40 MB | 1,555 GB/s (HBM2) |
| Hopper H100 SXM5 | 132 | 256 KB | 50 MB | 3.35 TB/s (HBM3) |
| Blackwell | 다이 2개를 칩 간 연결로 묶어 하나의 GPU처럼 (트랜지스터 2,080억 개) | | | |

뼈대(GPC → TPC → SM → 서브파티션)는 Volta 이후 거의 그대로고, 세대마다 **SM 수, Tensor Core 세대, L1·L2 용량, 메모리 대역폭**이 커져요. Blackwell은 두 다이를 묶는다는 점이 새롭지만, 소프트웨어 입장에서는 여전히 GPU 하나로 보여요. 세부 SM 구성은 제품마다 공개 수준이 달라서 이 글에서는 Hopper를 기준으로 삼을게요.

## 5. AMD로 읽기: CP → ACE → SE → WGP/CU

![AMD로 보기: RDNA 3와 CDNA 3의 계층](/assets/img/posts/2026-12-17-gpu-stack-01-hardware-skeleton/fig05.jpg)

**그림 5.** AMD는 그래픽·게이밍용 **RDNA**와 데이터센터용 **CDNA**, 두 계열을 따로 만들어요. 왼쪽은 RDNA 3의 Navi 31(RX 7900 XTX), 오른쪽은 CDNA 3의 MI300X예요.

### 5-1. 앞단: CP(CPF + CPC), ACE, SPI

AMD는 ROCm의 HIP 문서 "Hardware implementation"에 앞단을 꽤 자세히 공개해 뒀어요. 그 문서 기준으로 정리하면 이래요.

- **CP (Command Processor)**: CPU와 GPU 사이의 주 창구예요. 두 부분으로 나뉘어요.
  - **CPF (Command Processor Fetcher)**: 메모리에서 명령을 가져와요.
  - **CPC (Command Processor packet processor)**: 가져온 명령을 해석하는 **마이크로컨트롤러**예요. 커널 launch는 ACE로, 메모리 전송은 DMA 엔진으로 넘기고, 동기화와 메모리 fence도 처리해요.
- **ACE (Asynchronous Compute Engine)**: 커널을 **workgroup 단위로 쪼개** SPI에 보내요. ACE가 여러 개라서 여러 큐의 커널을 동시에 처리할 수 있어요. 여러 큐를 하드웨어 슬롯에 올리고 내리는 스케줄러 **HWS**도 이 근처에 있어요(10편).
- **SPI (Shader Processor Input, workgroup manager)**: 셰이더 엔진마다 있어요. ACE가 보낸 workgroup을 **자원이 남은 CU에 배치**하고, 커널 인자로 레지스터를 초기화하고, 한 workgroup의 wave들이 같은 CU에 올라가도록 보장해요. 이때 보는 자원이 **wave 슬롯, VGPR, SGPR, LDS** 네 가지예요(8편).

NVIDIA와 대응시키면, **CP ≈ 호스트 인터페이스/프런트엔드**, **ACE + SPI ≈ GigaThread 엔진이 하는 일**이에요. 이름과 나뉜 방식이 다를 뿐, "명령을 읽고 → 해석하고 → 블록 단위로 연산 유닛에 나눠 준다"는 흐름은 같아요.

### 5-2. RDNA: SE → SA → WGP → CU

RDNA 계열의 계층은 HIP 문서와 RDNA 백서 기준으로 이래요.

| 단계 | 이름 | 설명 | Navi 31 (RX 7900 XTX) |
|---|---|---|---|
| 클러스터 | **SE** (Shader Engine) | 래스터 등 그래픽 고정 기능과 SPI를 공유 | 6 |
| 중간 묶음 | **SA** (Shader Array) | 셰이더 어레이. L1 캐시 등을 공유 | 12 (SE당 2) |
| 연산 유닛 묶음 | **WGP** (Work Group Processor) | **CU 2개**를 묶은 단위. LDS 공유 | 48 |
| 연산 유닛 | **CU** (Compute Unit) | SIMD32 2개 | 96 |
| 레인 ("stream processor") | CU당 64 | | 6,144 |
| L2 / Infinity Cache | | | 6 MB / 96 MB |
| 메모리 | | | GDDR6 384비트, 960 GB/s |

RDNA 3의 Navi 31은 **칩렛** 구조예요. 연산부(GCD) 하나에 메모리 캐시 다이(MCD) 6개가 붙고, Infinity Cache와 메모리 인터페이스가 MCD 쪽에 있어요. NVIDIA에 직접 대응하는 블록은 없지만, "L2 뒤에 큰 캐시를 하나 더 둬서 메모리 대역폭 부족을 메운다"는 아이디어예요(4편).

### 5-3. CDNA 3: XCD → CU

데이터센터용 CDNA 계열은 그래픽 고정 기능을 빼고 연산·행렬 유닛에 집중해요. **WGP 개념이 없고 CU가 기본 단위**예요. CDNA 3 백서 기준 MI300X는 이래요.

- **XCD (Accelerator Complex Die) 8개**: 각 XCD에 스케줄러, 하드웨어 큐, **ACE 4개**, CU 40개(그중 38개 활성), **4 MB L2**가 있어요. 즉 **XCD 하나가 작은 GPU 한 개**에 가까워요.
- **IOD 4개**: XCD 아래에 깔린 다이로, **Infinity Cache 256 MB**, Infinity Fabric, 메모리 인터페이스를 갖고 있어요.
- **HBM3 8 스택, 192 GB, 5.3 TB/s**.
- 전체 CU는 8 × 38 = **304개**.

여기서 재미있는 점은 **L2가 XCD마다 따로**라는 거예요. 한 XCD의 L2에 있는 데이터가 다른 XCD의 L2에는 없을 수 있어요. 그래서 workgroup이 어느 XCD에 배치되는지가 캐시 효율에 영향을 줘요. NVIDIA도 A100부터 L2를 **두 파티션**으로 나눠, 각 파티션이 직접 연결된 GPC의 SM 요청을 맡게 했어요(Ampere 아키텍처 글). 큰 칩일수록 "캐시는 하나"라는 가정이 깨지기 시작해요.

### 5-4. 두 회사 나란히

| 공통 블록 | NVIDIA (Hopper) | AMD RDNA (3) | AMD CDNA (3) |
|---|---|---|---|
| 호스트 인터페이스 | PCIe 5 / NVLink-C2C | PCIe 4 | PCIe 5 / Infinity Fabric |
| 명령 프런트엔드 | 호스트 인터페이스·프런트엔드 (pushbuffer, GPFIFO) | **CP** = CPF + CPC | XCD마다 스케줄러·HW 큐 |
| 작업 분배기 | **GigaThread 엔진** | **ACE + SPI** | **ACE** (XCD당 4) + SPI |
| 연산 클러스터 | **GPC** (+ TPC) | **SE** (+ SA) | **XCD** |
| 연산 유닛 | **SM** (서브파티션 4개) | **WGP** = CU 2개 | **CU** |
| 마지막 캐시 | L2 (50 MB) | L2 + Infinity Cache | XCD별 L2 + Infinity Cache |
| DRAM | HBM3 | GDDR6 | HBM3 |
| 복사 전용 엔진 | **copy engine (CE)** | **SDMA** | **SDMA** |
| GPU 간 연결 | NVLink | (게이밍 칩은 없음) | Infinity Fabric |

## 6. 칩 위의 두 흐름: 명령과 데이터

![두 개의 흐름: 명령과 데이터](/assets/img/posts/2026-12-17-gpu-stack-01-hardware-skeleton/fig06.jpg)

**그림 6.** 노란 길은 명령, 파란 길은 데이터예요. 두 길은 같은 칩 위에 있지만 성격이 전혀 달라요.

블록도를 "칸"으로만 외우면 금방 잊어요. **무엇이 어느 길로 흐르는지**로 보면 오래 남아요.

### 6-1. 명령 흐름 (노랑): 작고, 지연이 중요하다

커널을 한 번 launch하면 이런 일이 일어나요.

```text
① 런타임(사용자 공간)이 메모리의 큐에 "커널 dispatch 패킷"을 쓴다 (수십 바이트)
② 도어벨: GPU의 특정 레지스터에 "새 일 있음"을 쓴다 (PCIe 쓰기 한 번)
③ 프런트엔드(CP / 호스트 인터페이스)가 큐에서 패킷을 읽어 해석한다
④ 작업 분배기(ACE·SPI / GigaThread)가 grid를 블록(workgroup)으로 쪼갠다
⑤ 자원이 남은 SM/CU에 블록을 올리고, 레지스터에 인자를 채워 warp/wave를 시작한다
```

명령은 몇십 바이트짜리 "무엇을 하라"예요. 크기는 작지만 **지연**이 중요해요. 커널이 수 마이크로초짜리라면, launch에 몇 마이크로초가 걸리는 것만으로 GPU가 놀아요. LLM decode처럼 작은 커널을 수백 개 연달아 띄우는 경우 이 오버헤드가 눈에 띄어서, CUDA Graph나 HIP Graph로 launch를 묶는 기법이 나와요(10편, 17편).

### 6-2. 데이터 흐름 (파랑): 크고, 대역폭이 중요하다

```text
레지스터 ◀▶ L1 / shared memory(LDS) ◀▶ L2 ◀▶ (Infinity Cache) ◀▶ HBM·GDDR
                                                      ▲
                       호스트 메모리 ◀── PCIe ──▶ DMA/copy 엔진
```

데이터는 기가바이트 단위로 흘러요. 여기서는 **대역폭**이 핵심이에요. 위로 올라갈수록(레지스터 쪽) 작고 빠르고, 아래로 갈수록(HBM 쪽) 크고 느려요. LLM의 가중치는 HBM에 있고, 토큰 하나를 만들 때마다 가중치 전체를 한 번씩 읽어야 해서 이 파란 길의 맨 아래 대역폭이 속도 상한이 돼요(8절, 4편).

### 6-3. 왜 둘을 구분해야 하나

성능 문제를 볼 때 첫 질문이 "노란 길 문제인가, 파란 길 문제인가?"예요.

- 커널 사이에 GPU가 비어 있다 → **노란 길**(launch 오버헤드, 동기화, CPU 쪽 지연). 프로파일러 타임라인에서 커널 사이 빈칸으로 보여요(15편).
- 커널 하나가 오래 걸리고 연산 유닛 사용률이 낮다 → **파란 길**(메모리 대역폭, 캐시 미스). 하드웨어 카운터로 봐요.

## 7. 메모리 복사는 누가 하나: DMA 엔진

![메모리 복사는 누가 하나](/assets/img/posts/2026-12-17-gpu-stack-01-hardware-skeleton/fig07.jpg)

**그림 7.** 복사 전용 엔진 덕분에 "다음 입력 복사 · 이번 계산 · 이전 결과 복사"를 동시에 진행할 수 있어요.

`cudaMemcpy`/`hipMemcpy`를 부르면 누가 바이트를 옮길까요? 연산 유닛(SM/CU)이 load/store로 옮길 수도 있지만, GPU에는 **복사만 하는 전용 DMA 블록**이 따로 있어요.

- **NVIDIA: copy engine (CE).** `cudaMemcpyAsync`로 호스트↔디바이스 복사를 하면 copy engine이 처리해요. 동시에 몇 개의 복사를 겹칠 수 있는지는 `cudaDeviceProp.asyncEngineCount`로 알 수 있어요(1이면 한 방향, 2면 양방향 동시 복사 가능).
- **AMD: SDMA (System DMA).** HIP 문서는 대부분의 GPU에 DMA 엔진이 2개 있어서 양방향 전송을 동시에 할 수 있다고 설명해요. CP가 메모리 전송 명령을 DMA 엔진에 넘겨요. ROCm에는 `HSA_ENABLE_SDMA=0` 환경 변수가 있는데, 이걸 끄면 SDMA 대신 **셰이더 커널(blit kernel)** 로 복사해요. 즉 "복사도 커널로 할 수 있지만, 전용 엔진을 쓰면 연산 유닛을 비워 둘 수 있다"는 뜻이에요.

복사를 계산과 겹치려면 조건이 몇 개 있어요.

1. **스트림(큐)을 나눠야** 해요. 같은 스트림 안의 작업은 순서대로 실행되니까요.
2. **호스트 메모리가 pinned(page-locked)** 여야 해요. 일반 메모리는 OS가 언제든 다른 곳으로 옮길 수 있어서, DMA 엔진이 직접 읽으려면 페이지를 고정해야 해요(`cudaHostAlloc`, `hipHostMalloc`). 고정되지 않은 메모리를 복사하면 드라이버가 중간에 고정 버퍼로 한 번 더 복사해요.
3. 복사 대역폭의 상한은 PCIe예요. PCIe 4.0 x16은 이론상 한 방향 약 32 GB/s, 5.0 x16은 약 64 GB/s로, HBM(TB/s)보다 수십 배 느려요. 그래서 LLM 서빙은 가중치를 **처음에 한 번** GPU에 올려 두고, 토큰마다 PCIe를 건너지 않게 만들어요.

## 8. 숫자로 감 잡기: 계산은 넘치고, 메모리는 모자란다

![숫자로 감 잡기](/assets/img/posts/2026-12-17-gpu-stack-01-hardware-skeleton/fig08.jpg)

**그림 8.** H100 SXM의 피크 연산을 HBM 대역폭(3.35 TB/s)으로 나눈 값. 바이트 하나를 읽을 시간에 수백 번 연산할 수 있다는 뜻이에요.

H100 SXM의 공개 사양을 몇 개 나눠 보면 GPU의 성격이 보여요.

```text
FP32 (CUDA core)       : 약 67 TFLOPS      ÷ 3.35 TB/s ≈  20 FLOP/byte
BF16 Tensor Core (dense): 약 989 TFLOPS     ÷ 3.35 TB/s ≈ 295 FLOP/byte
FP8  Tensor Core (dense): 약 1,979 TFLOPS   ÷ 3.35 TB/s ≈ 591 FLOP/byte
(NVIDIA 사양표의 Tensor 수치는 희소성 포함 값이라, dense는 그 절반)
```

"바이트 하나를 HBM에서 가져오는 동안 Tensor Core는 300번 가까이 계산할 수 있다"는 뜻이에요. 그런데 배치 1 LLM decode의 핵심 연산(행렬 × 벡터, GEMV)은 BF16 가중치 2바이트를 읽을 때마다 곱하기·더하기 2번, 즉 **약 1 FLOP/byte**밖에 안 돼요. 그래서 decode는 Tensor Core가 거의 놀고 **HBM 대역폭이 속도를 정해요.** 이 비율 계산이 roofline 모델이고, 4편에서 자세히 그려요.

이 숫자에서 1편의 두 가지 결론이 나와요.

- GPU 칩 면적의 대부분이 연산에 쓰여도, **연산 유닛을 채우는 건 메모리 쪽**이에요. 그래서 데이터센터 GPU는 HBM, 큰 L2, Infinity Cache에 계속 투자해요.
- 계산을 메모리 읽기에 비해 많이 하는 커널(큰 배치의 GEMM, prefill)만 피크 연산에 가까이 가요.

## 9. 모바일·통합 GPU는 무엇이 다른가

스마트폰과 노트북의 내장 GPU도 같은 뼈대(프런트엔드 → 분배기 → 연산 유닛 → 캐시 → 메모리)를 갖고 있어요. 다른 점은 주로 메모리 쪽이에요.

- **메모리를 CPU와 함께 써요.** 따로 HBM이나 GDDR이 없고, SoC의 LPDDR을 CPU·NPU·디스플레이와 나눠 써요. 대역폭은 수십 GB/s 수준(최신 플래그십 SoC가 대략 60~90 GB/s)이라 데이터센터 GPU보다 수십 배 작아요.
- **복사가 필요 없거나 적어요.** CPU와 GPU가 같은 물리 메모리를 쓰니, 이론적으로는 데이터를 옮기지 않고 매핑만 바꿔도 돼요(5편의 주소 공간 이야기와 연결돼요).
- **전력이 가장 큰 제약**이에요. 같은 일을 하더라도 클럭을 낮추고, 쓰지 않는 블록은 꺼요.

AMD RDNA 계열을 모바일용으로 만든 Samsung Xclipse GPU가 대표적인 예이고, 2편에서 WGP 수와 함께 다뤄요. Arm Mali/Immortalis와 Qualcomm Adreno도 이름만 다를 뿐 같은 원리(스레드 묶음을 SIMD로 실행하고, 묶음을 번갈아 실행해 지연을 가림)로 동작해요.

## 흔한 오해 다섯 가지

| 오해 | 실제 | 다루는 편 |
|---|---|---|
| "GPU 코어는 CPU 코어보다 수천 개 많다" | "CUDA core"·"stream processor"는 레인 하나. CPU 코어에 해당하는 건 SM/CU 쪽 | 2 |
| "GPU 스레드는 가벼운 CPU 스레드다" | warp/wave 단위로 묶여 **같은 명령**을 실행. 하나만 따로 놀면 묶음 전체가 느려짐 | 3 |
| "메모리 복사도 SM/CU가 한다" | 기본은 **전용 DMA 엔진**(copy engine, SDMA). 설정에 따라 커널로 복사하기도 함 | 1 |
| "L2는 칩 전체에 하나다" | 큰 칩은 L2가 파티션이나 XCD별로 나뉨. 데이터 위치가 성능에 영향 | 4 |
| "TFLOPS가 두 배면 LLM decode도 두 배 빨라진다" | 배치 1 decode는 HBM 대역폭이 상한. 연산 피크는 대부분 놀고 있음 | 4, 17 |

## 자주 묻는 질문

**Q. GigaThread 엔진과 AMD의 ACE는 정확히 같은 블록인가요?**
역할은 비슷하지만 1:1로 같은 블록이라고 말할 근거는 없어요. NVIDIA는 앞단의 세부 구조를 거의 공개하지 않고, AMD는 CP·ACE·SPI로 나눠 공개했어요. "커널을 블록/workgroup으로 쪼개 연산 유닛에 배분하는 일"을 하는 곳이라는 수준에서만 대응시키는 게 안전해요.

**Q. SM과 CU 중 어느 쪽이 더 큰가요?**
단순 비교는 어려워요. H100 SM 하나에는 FP32 레인 128개가, RDNA CU 하나에는 64개가, RDNA WGP(CU 2개)에는 128개가 있어요. 그래서 레인 수로는 **SM ≈ WGP**에 가깝고, CDNA에서는 **SM ≈ CU**로 비교하는 경우가 많아요. 2편에서 내부를 열어 보고 비교해요.

**Q. 그래픽 블록(래스터라이저, ROP)은 compute에서 아예 안 쓰이나요?**
compute 커널은 쓰지 않아요. 그래서 데이터센터용 칩(CDNA, H100)은 그래픽 고정 기능을 크게 줄이거나 빼고 그 면적을 연산·캐시에 써요. 다만 명령 프런트엔드와 큐 같은 구조는 그래픽에서 물려받은 거라, 7편에서 한 번 봐요.

**Q. 프런트엔드에 마이크로컨트롤러가 있다는 건, GPU에 펌웨어가 돈다는 뜻인가요?**
네. 명령 패킷을 해석하고, 큐를 하드웨어 슬롯에 올리고 내리고, 전원을 관리하는 일 상당 부분을 GPU 안의 작은 프로세서들이 펌웨어로 해요. 리눅스에서 GPU 드라이버가 부팅할 때 펌웨어 파일을 불러오는 이유예요(10편).

## 퀴즈

1. CPU가 비순차 실행과 큰 캐시에 면적을 쓰는 목적은? GPU는 그 대신 무엇에 면적을 쓰나요? → CPU는 한 스레드의 **지연을 줄이려고**, GPU는 **연산 유닛과 큰 레지스터 파일**에 써서 많은 warp/wave를 올려 두고 지연을 **가려요**.
2. AMD GPU에서 메모리의 명령을 가져와 해석하는 블록의 이름과 두 구성 요소는? → **CP**, 명령을 가져오는 **CPF**와 해석하는 마이크로컨트롤러 **CPC**.
3. H100 SXM5에 SM이 132개이고 SM당 FP32 레인이 128개라면 "CUDA core"는 몇 개인가요? → 132 × 128 = **16,896**.
4. MI300X의 CU 304개는 어떻게 나온 숫자인가요? → XCD 8개 × 활성 CU 38개 (XCD당 물리적으로는 40개).
5. 복사와 계산을 겹치려면 필요한 조건 두 가지는? → **다른 스트림(큐)** 을 쓰고, 호스트 메모리를 **pinned**로 할당해요.
6. H100에서 BF16 Tensor Core dense 피크를 HBM 대역폭으로 나누면 약 몇 FLOP/byte인가요? 배치 1 decode는? → 약 **295 FLOP/byte**, decode GEMV는 약 **1 FLOP/byte**라 대역폭에 묶여요.

## 정리

![1편 정리](/assets/img/posts/2026-12-17-gpu-stack-01-hardware-skeleton/fig09.jpg)

**그림 9.** 1편 정리.

- CPU는 **지연을 줄이고**(비순차 실행, 분기 예측, 큰 캐시), GPU는 **지연을 가려요**(많은 warp/wave를 칩 안에 올려 두고 비용 없이 번갈아 실행). 그래서 GPU는 일이 충분히 많아야 제 성능이 나와요.
- 어느 GPU든 **호스트 인터페이스 → 명령 프런트엔드 → 작업 분배기 → 연산 클러스터 → L2 → 메모리 컨트롤러**에 **DMA 엔진**이 붙은 구조예요.
- NVIDIA: **GPC → TPC → SM(서브파티션 4개)**, 앞단은 호스트 인터페이스와 **GigaThread 엔진**, 복사는 **copy engine**.
- AMD: **CP(CPF + CPC) → ACE → SPI → SE → SA → WGP/CU**, 복사는 **SDMA**. 데이터센터용 CDNA 3는 **XCD**(작은 GPU 한 개)를 8개 묶어요.
- 칩 위에는 **명령(작고 지연이 중요)** 과 **데이터(크고 대역폭이 중요)** 두 흐름이 있어요. LLM decode의 상한은 파란 길 맨 아래의 HBM 대역폭이에요.

다음 2편에서는 연산 유닛 하나(SM, CU, WGP)를 열어서 warp, wave, SIMD, "CUDA core"가 각각 무엇인지 한 그림 위에 맞춰 봐요.

## 참고 (공개 자료)

- AMD ROCm, HIP 문서 — "Hardware implementation" (CPU·GPU 면적 배분, CP = CPF + CPC, ACE, DMA 엔진, SPI, SE/SA/CU 계층). <https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html>
- AMD, "AMD CDNA 3 Architecture" 백서 (XCD당 ACE 4개·CU 40개 중 38개 활성·4 MB L2, Infinity Cache 256 MB, HBM3 192 GB·5.3 TB/s). <https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf>
- AMD, "RDNA Architecture" 백서 (WGP, CU, SIMD32). <https://www.amd.com/system/files/documents/rdna-whitepaper.pdf>
- Wikipedia, "RDNA 3" (Navi 31 GCD + MCD 구조, RX 7900 XTX 96 CU·96 MB Infinity Cache·960 GB/s, L2 6 MB). <https://en.wikipedia.org/wiki/RDNA_3>
- NVIDIA Technical Blog, "NVIDIA Hopper Architecture In-Depth" (GH100 GPC/TPC/SM 구성, H100 SXM5 132 SM, 50 MB L2, 256 KB L1/shared, TMA, thread block cluster). <https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/>
- NVIDIA Technical Blog, "NVIDIA Ampere Architecture In-Depth" (A100 108 SM, 192 KB L1/shared, 40 MB L2, 1,555 GB/s). <https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/>
- NVIDIA H100 제품 사양 (FP32 67 TFLOPS, Tensor 성능, HBM 3.35 TB/s). <https://www.nvidia.com/en-us/data-center/h100/>
- NVIDIA, "Blackwell Architecture" (트랜지스터 2,080억 개, 레티클 한계 크기 다이 2개 연결). <https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/>
- NVIDIA CUDA Runtime API — `cudaDeviceProp::asyncEngineCount`. <https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaDeviceProp.html>
- NVIDIA, CUDA C++ Programming Guide (SM당 최대 스레드·레지스터 수, compute capability 표). <https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- NVIDIA, open-gpu-doc (호스트·pushbuffer·GPFIFO 등 공개 하드웨어 문서). <https://github.com/NVIDIA/open-gpu-doc>
- ROCm 문서 — 환경 변수 `HSA_ENABLE_SDMA`. <https://rocm.docs.amd.com/en/latest/reference/env-variables.html>
- AMD GPUOpen, "Occupancy explained" (SIMD당 wave 슬롯, 지연 가리기). <https://gpuopen.com/learn/occupancy-explained/>

---

> **GPU HW→SW 스택 시리즈** · 1/17  
> ← 이전: [0. 시리즈 지도: vLLM에서 GPU 실리콘까지](/blog/2026/12/17/gpu-stack-00-series-map/) · → 다음: [2. SM vs CU vs WGP: warp·wave·SIMD 용어 정리와 Xclipse](/blog/2026/12/17/gpu-stack-02-sm-cu-wgp/)
