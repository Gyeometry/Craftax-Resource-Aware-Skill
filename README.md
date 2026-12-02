# Craftax: 동결 PPO-RNN의 자원 인식형 Skill 개입

**강화학습 구현·확장 연구 프로젝트 및 포트폴리오**

## 공동작업자 (Contributors)

**한밭대학교 · 사물인터넷 프로젝트 2 · LINKLAB (오전반 12팀)**

| 이름 | GitHub |
|---|---|
| 김겸 | [Gyeometry](https://github.com/Gyeometry) |
| 문형준 | [munh36369-ship-it](https://github.com/munh36369-ship-it) |
| 채민기 | [chaemingi29-a11y](https://github.com/chaemingi29-a11y) |

---

본 프로젝트는 Craftax-Classic에서 철 도구 제작에 필요한 자원을 확보하고도 작업대와 화로를 함께 이용할 수 있는 상태에 도달하지 못하는 문제를 다룬다.

기본 정책은 **Invalid Action Masking**을 적용한 PPO-RNN이다. 기본 정책의 가중치를 동결하고, 규칙 기반 Planner의 행동 시연으로 별도의 **상태 구성 Skill**을 학습하였다. **자원 인식형 시작 조건**은 설비를 설치한 뒤에도 최종 제작에 필요한 재료가 남는지 판단한다. Skill 실행 중 설비 설치에 실패하거나 같은 위치를 왕복하면 **실행 중 설비 복구**가 남은 행동 예산 안에서 접근 경로를 찾는다.

평가에서는 자원 인식형 시작 조건의 효과, 자원 공급·설비 복구·후속 도구 지원을 결합한 전체 체계의 성능, 실행 중 설비 복구만의 효과를 각각 비교하였다.

본 저장소에는 실행 코드, 학습된 모델, 평가 설정, 결과 CSV 및 재현 검증 도구를 포함한다.

> **License Notice**
>
> 본 프로젝트는 학술 연구 및 교육 목적의 재현을 위해 제공된다. 저작권자가 소유한 자체 구현 코드에는 [PolyForm Noncommercial License 1.0.0](LICENSE)이 적용되며, **상업적 이용에는 별도의 사전 허락이 필요하다.**
>
> 제3자 코드는 각 원본 라이선스를 따르며, 학습된 모델은 별도로 명시된 이용 조건을 따른다. 논문 게재 승인 후에는 자체 코드와 모델의 공개 라이선스를 확대할 예정이다.

---

## 1. 선정 논문 및 원본 저장소

본 프로젝트는 Craftax 환경과 공식 PPO-RNN 구현을 기반으로 수행되었다.

- **선정 논문:** [Craftax: A Lightning-Fast Benchmark for Open-Ended Reinforcement Learning](https://arxiv.org/abs/2402.16801)
- **환경 원본:** [MichaelTMatthews/Craftax](https://github.com/MichaelTMatthews/Craftax)
- **PPO-RNN 원본:** [MichaelTMatthews/Craftax_Baselines](https://github.com/MichaelTMatthews/Craftax_Baselines)
- **사용 환경 소스:** `d8499d3da008f21c8b67404aae72551c9b1d636a`

공식 환경 및 PPO-RNN의 원래 구현과 직접 수정·확장한 부분은 [수행 내역](docs/PROJECT_WORK.md) 및 [출처 및 관련 연구](docs/REFERENCES.md)에 구분하여 기록하였다.

## 2. 연구 배경 및 문제 정의

### 2.1 PPO-RNN 재현 및 기존 기법 적용

Craftax는 탐험, 자원 수집, 제작, 전투 등 다양한 행동을 요구하는 강화학습 벤치마크이다.

공식 PPO-RNN을 기반으로 학습·평가 환경을 구성하고, 현재 상태에서 수행할 수 없는 행동을 정책의 선택 대상에서 제외하는 공개 기법인 **Invalid Action Masking**을 적용하였다.

| 조건 | 초기 평가 평균 Raw Return |
|---|---:|
| 기존 PPO-RNN | 약 11.81 |
| PPO-RNN + Invalid Action Masking | 약 14.13 |

이 단계에서 구축한 행동 마스킹 정책을 상태 구성 연구의 기본 정책으로 사용하였다. 초기 평가와 4절의 주 평가는 월드와 평가 설정이 다르다.

### 2.2 상태 구성 문제 발견

철 도구를 제작하려면 재료를 확보하고, 작업대와 화로를 함께 이용할 수 있는 위치에 선 뒤, 제작 행동을 선택해야 한다. 행동 마스킹을 적용한 정책에서도 재료를 보유하고 설비 배치나 접근에 실패하는 경우가 관찰되었다.

이에 따라 철 도구 제작 과정을 다음 세 단계로 구분하였다.

1. **Resource Acquisition** — 제작에 필요한 자원 확보
2. **State Construction** — 설비 접근 및 설치를 통한 제작 가능 상태 구성
3. **Action Execution** — 준비된 상태에서 실제 제작 행동 수행

규칙 기반 Planner가 상태 구성까지만 담당하는 조건과 최종 제작까지 담당하는 조건을 비교하여, 상태 구성이 기본 정책의 주요 병목 중 하나임을 확인하였다.

## 3. 제안 방법

### 3.1 Frozen PPO-RNN

Invalid Action Masking을 적용한 PPO-RNN을 기본 정책으로 사용한다.

- 학습된 PPO-RNN의 가중치를 동결한다.
- 일반적인 탐험, 자원 수집, 전투 및 제작은 PPO-RNN이 담당한다.
- Skill이 행동하는 동안에도 실제 환경 관측으로 PPO의 GRU 상태를 갱신한다.
- Skill 개입이 끝나면 PPO-RNN이 갱신된 상태에서 행동 선택을 이어간다.

### 3.2 Learned State-Construction Skill

규칙 기반 State-Construction Planner의 행동 시연을 수집하고, Behavior Cloning으로 PPO-RNN과 독립된 CNN-GRU 기반 Skill을 학습하였다.

Skill은 현재 공개 관측을 바탕으로 이동, 설비 접근, 설치 행동을 연속적으로 선택한다. 기본 Skill 실행기는 에피소드당 최대 한 번 개입하며, 한 번의 호출에서 최대 **16개 기본 행동(Primitive Action)**을 실행한다. 작업대와 화로를 함께 이용할 수 있는 상태에 도달하거나 중단 조건을 만나면 PPO-RNN에 제어권을 반환한다.

Skill의 완료 기준은 **철 도구를 제작할 수 있는 상태에 도달하는 것**이다. 철곡괭이나 철검을 실제로 획득했는지는 별도 업적 지표로 집계한다.

### 3.3 Resource-Aware Initiation

작업대나 화로를 새로 설치하면 최종 철 도구 제작에 사용할 재료가 줄어든다. 자원 인식형 시작 조건은 현재 보유량이 **최종 제작에 필요한 재료와 부족한 설비의 설치 비용을 합한 양**을 충족할 때 Skill을 시작한다. 조건을 충족하지 못하면 PPO-RNN이 계속 행동한다.

- **RULE** — 목표 제작 재료와 설비 설치 비용을 직접 지정하여 시작 여부를 판단한다.
- **AUTO** — 기존 Action Mask에서 확인한 목표 제작 요건과 Skill 실행 기록에서 추정한 설비 설치 비용으로 시작 조건을 도출한다.

두 방식 모두 실행 시점에는 결정적 규칙으로 시작 여부를 판단한다.

### 3.4 전체 실행 구조

```mermaid
flowchart LR
    O[환경 관측] --> G{자원 인식형 시작 조건}
    G -->|미충족| P[동결 PPO-RNN]
    G -->|충족| S[상태 구성 Skill]
    S --> D{설치 실패 또는 반복 왕복}
    D -->|복구 조건 미충족| A[Skill 제안 행동 실행]
    D -->|복구 조건 충족 및 경로 확보| R[설비 접근 또는 설치 행동 실행]
    A --> T{목표 도달 또는 중단}
    R --> T
    T -->|계속| S
    T -->|종료| P
    P --> O
```

**실행 중 설비 복구**는 같은 방향으로 실패한 설치를 다시 제안하거나 다음 이동이 반복 왕복을 이어갈 때 작동한다. 안전 조건을 만족하고 공개 관측 격자에서 너비 우선 탐색(BFS)으로 경로를 찾으면, 해당 시점의 Skill 제안을 설비 접근 또는 설치 행동으로 교체한다. 복구 행동도 기존 호출의 **16행동 예산**에 포함된다.

**전체 복구 체계**는 실행 중 설비 복구와 함께 시작 전 자원 공급 및 후속 도구 지원을 사용한다. 4.5절은 세 기능을 결합한 체계를 평가하고, 4.6절은 실행 중 설비 복구만 활성화한 통제 비교를 다룬다.

[기본 정책과 Skill의 구조](docs/ARCHITECTURE.md) · [설비 복구 흐름도](assets/execution_recovery_overview.png)

---

## 4. 실험 결과

각 평가는 동일한 조건 안에서 모델·월드·난수 설정을 대응시켜 비교하였다. 각 평가 집합의 평균은 따로 집계하였다. **Raw Return**은 게임 시작부터 종료까지 얻은 비할인 누적보상이다.

### 4.1 전체 게임 성능

8개의 기본 정책·Skill 조합을 256개 평가 월드와 2개 난수 설정에서 실행하여 조건당 **4,096게임**을 평가하였다.

| 평가 조건 | 평균 Raw Return | 기본 정책 대비 |
|---|---:|---:|
| PPO-RNN + Invalid Action Masking | 14.26577 | — |
| 기본 정책 + Learned Skill 즉시 개입 | 14.39053 | +0.12476 |
| 기본 정책 + Learned Skill + 자원 인식형 시작 조건(RULE) | **14.49502** | **+0.22925** |
| 기본 정책 + 규칙 기반 상태 구성 Planner | 14.55605 | +0.29028 |
| 기본 정책 + 규칙 기반 전체 제작 Planner | 14.56704 | +0.30127 |

**Learned Skill과 RULE을 결합한 조건**은 기본 정책보다 평균 Raw Return이 **0.22925** 높았다. 모델별 대응 평균 차이의 95% t 신뢰구간은 **[+0.17460, +0.28389]**였으며, 8개 모델 조합 모두에서 차이가 양수였다.

동일한 Learned Skill을 사용하는 두 조건끼리 비교하면, 즉시 개입에서 RULE로 시작 조건을 바꿨을 때의 차이는 **+0.10449**였다. 표의 Planner 두 조건은 규칙 기반 제어기가 상태 구성 또는 전체 제작 과정을 직접 수행하는 비교 조건이다.

### 4.2 자원 인식형 시작 조건의 효과

동일한 PPO-RNN과 Skill을 사용하고 시작 조건만 달리하였다.

| 평가 지표 | 즉시 개입 | 자원 인식형 개입(RULE) |
|---|---:|---:|
| Skill 시작 횟수 | 1,753 | 1,423 |
| 상태 구성 완료 횟수 | 761 | 1,168 |
| 호출당 상태 구성 완료율 | 43.41% | **82.08%** |
| Skill이 실행한 기본 행동 합계 | 16,344 | **6,843** |

RULE에서는 Skill을 더 적게 호출하면서도 상태 구성을 완료한 횟수가 늘었다. 이 비교에서 Skill 가중치는 같으며, 시작 조건에 따라 개입 대상과 시점이 달라진다.

### 4.3 주요 업적 변화

| 업적을 달성한 게임 수 | 기본 정책 | 기본 정책 + Skill + RULE |
|---|---:|---:|
| 철곡괭이 획득 | 158 | 569 |
| 철검 획득 | 151 | 653 |
| 다이아몬드 획득 | 8 | 26 |

각 열의 분모는 4.1절과 같은 **4,096게임**이다. 철 도구 획득은 두 업적 모두에서 늘었으며, 다이아몬드 획득은 Skill과 RULE을 결합한 조건에서도 26게임이었다.

### 4.4 자동 자원 조건 도출 검증

별도의 **1,024개 대응 게임**에서 직접 정의한 RULE과 자동 도출한 AUTO를 비교하였다. 두 조건의 평균 Raw Return은 모두 **14.68887**이었으며, 대응 게임별 Return, 게임 길이, Skill 개입 횟수 및 22개 업적 결과가 일치하였다.

[4,096게임 주 평가 및 1,024게임 검증 결과](docs/RESULTS.md)

### 4.5 전체 복구 체계의 성능

**192개 대응 개발 게임**에서 AUTO와 자원 공급·실행 중 설비 복구·후속 도구 지원을 결합한 전체 복구 체계를 비교하였다.

| 평가 지표 | AUTO | 전체 복구 체계 |
|---|---:|---:|
| 평균 Raw Return | 14.621 | **14.834** |
| 철곡괭이 획득 게임 수 | 48 | **70** |
| 철검 획득 게임 수 | 26 | **46** |
| 호출당 상태 구성 완료율(완료/호출) | 85.4% (70/82) | **98.9% (90/91)** |

철 도구 획득은 조건당 192게임을 기준으로 집계하였다. 완료율의 분모는 각 조건에서 실제로 발생한 Skill 호출 수로, AUTO는 82회, 전체 복구 체계는 91회였다.

### 4.6 실행 중 설비 복구의 효과

별도의 **512개 대응 게임**에서 AUTO와 실행 중 설비 복구만 활성화한 조건을 비교하였다. 두 조건은 같은 159개 게임에서 각각 한 번씩 Skill을 호출하였다.

| 평가 지표 | AUTO | 실행 중 설비 복구만 적용 |
|---|---:|---:|
| 상태 구성 완료 / Skill 호출 | 127 / 159 | **145 / 159** |
| 호출당 상태 구성 완료율 | 79.87% | **91.19%** |
| 평균 Raw Return | 14.35781 | **14.39297** |
| 외부 개입 행동 합계 | 752 | **578** |

설비 복구 조건의 외부 개입 행동은 **학습된 Skill이 실행한 530회와 복구기가 실행한 48회를 합한 578회**였다. 동일한 호출 조건에서 완료가 18회 늘었고, 외부 개입 행동 수는 **23.1%** 줄었다.

[512게임 평가 설정 및 재현 명령](docs/EXECUTION_RECOVERY.md) · [조건별 에피소드 CSV](experiments/execution_recovery/episodes.csv) · [복구 성공·실패 대응 궤적](assets/execution_recovery_paired_trajectories.png)

---

## 5. 설치 및 실행

주 평가와 자동 시작 조건 검증은 **Python 3.12와 CPU 실행**을 기준으로 한다. 저장소에는 평가용 동결 체크포인트와 필요한 Craftax 소스가 포함되어 있다. 패키지 설치에는 인터넷 연결이 필요하다.

### 5.1 Windows PowerShell

저장소 루트에서 다음 명령을 실행한다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c requirements-cpu.lock

$env:JAX_PLATFORMS = "cpu"
$env:JAX_DEFAULT_MATMUL_PRECISION = "highest"

.\.venv\Scripts\python.exe verify.py --out runs/verification.json
```

### 5.2 Linux / WSL

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -c requirements-cpu.lock

export JAX_PLATFORMS=cpu
export JAX_DEFAULT_MATMUL_PRECISION=highest

.venv/bin/python verify.py --out runs/verification.json
```

### 5.3 실제 게임 평가

위 명령은 설치 상태와 기본 자산·모델을 검증한다. 실제 게임을 실행할 때는 평가에 맞는 안내를 사용한다.

- [주 평가 및 자동 시작 조건 실행 안내](docs/EXECUTION_GUIDE.md) — 모델 조합, 월드·난수 설정, CLI 옵션, 결과 파일 및 검산 절차
- [512게임 설비 복구 실행 안내](docs/EXECUTION_RECOVERY.md) — Windows x64 CPU와 Python 3.11에서 `reproduce_followup.py`를 이용한 소규모 실행 및 조건당 512게임 재현

## 6. 직접 수행한 작업

본 프로젝트에서는 공식 구현을 기반으로 다음 작업을 수행하였다.

1. **PPO-RNN 재현** — 공식 환경과 PPO-RNN 기반 학습·평가 환경 구성 및 동작 검증
2. **행동 마스킹 기법 적용** — Invalid Action Masking 구현 및 효과 확인
3. **실패 원인 분석** — 철 제작 과정을 자원 확보, 상태 구성, 최종 행동 실행으로 구분하여 병목 분석
4. **규칙 기반 Planner 구현** — 상태 구성과 최종 제작 행동을 분리한 비교 실험 수행
5. **별도 Skill 학습** — Planner의 행동 시연을 이용한 CNN-GRU 기반 Behavior Cloning
6. **선택적 Skill 실행기 구현** — PPO 가중치 동결, GRU 상태 갱신, Skill 개입·종료·복귀 처리
7. **자원 인식형 시작 조건 구현** — 최종 제작 재료와 설비 설치 비용을 고려한 RULE 및 AUTO 검증
8. **복구 체계 구성 및 비교** — 자원 공급, 실행 중 설비 복구, 후속 도구 지원을 결합하고 설비 복구의 효과를 별도 평가
9. **결과 검증** — 동일 모델·월드·난수 설정의 대응 평가와 행동 기록, 보상 및 GRU 상태 검증
10. **재현 패키지 구성** — 평가 코드, 동결 모델, 의존성, 결과 CSV 및 검산 도구 정리

[상세 수행 내역](docs/PROJECT_WORK.md)

## 7. 재현 범위 및 한계

본 저장소는 학습된 정책과 Skill의 동결 파라미터를 사용하여 평가를 재현하는 데 초점을 둔다.

포함된 주요 자산은 다음과 같다.

- PPO-RNN 체크포인트 8개
- State-Construction Skill 체크포인트 8개
- 비교에 사용한 시작 분류 Head 1개
- 고정 환경 소스 및 모델 정보
- 에피소드별 평가 CSV와 설비 복구 대응 궤적
- 평가 및 검산 스크립트

CPU 환경에서 체크포인트 역직렬화, Forward 실행, 소규모 게임 평가 및 원본 결과와의 대응 검증을 수행하였다. 하드웨어에 따른 수치 연산 차이로 실제 게임 궤적은 달라질 수 있다.

전체 복구 체계의 결과는 192개 대응 개발 게임에서 관찰한 결합 효과다. 실행 중 설비 복구의 기여는 별도 512게임 비교로 평가하였다. 두 평가 모두 Craftax-Classic의 철 도구 제작을 대상으로 하며, 다른 제작 목표에 대한 일반화는 별도 검증이 필요하다.

PPO의 가중치를 동결해도 Skill이 선택한 행동에 따라 다음 관측과 게임 궤적은 달라질 수 있다.

[재현 조건](docs/REPRODUCIBILITY.md) · [한계 및 반례](docs/LIMITATIONS.md)

---

## 8. 저장소 구조

```text
Craftax-Resource-Aware-Skill/
├── README.md
├── LICENSE
├── NOTICE
├── THIRD_PARTY_NOTICES.md
├── run.py
├── compare.py
├── verify.py
├── reproduce_followup.py       512게임 설비 복구 평가 및 검증
├── requirements.txt
├── requirements-cpu.lock
├── requirements-repro.txt
├── requirements-followup.lock
├── src/                        모델·Mask·Planner·Skill·시작 조건
├── models/                     평가용 동결 체크포인트
├── vendor/                     공식 환경 및 기반 코드
├── configs/                    평가 설정
├── reference/                  주 평가 및 AUTO 검증의 에피소드별 원본 결과
├── results/                    결과표 및 검산 자료
├── experiments/                설비 복구 실행 코드·평가 기록·대응 궤적
├── docs/                       연구 과정·구조·실행·결과·한계
├── assets/                     연구 구조도 및 궤적 그림
├── validation/                 재현 검증 자료
├── LICENSES/                   제3자 라이선스 전문
└── scripts/                    코드·링크·결과 검증 도구
```

## 9. 라이선스 및 이용 조건

### 9.1 자체 구현 코드

**Copyright (c) 2026 Gyeom Kim**

본 프로젝트에서 저작권자가 소유한 자체 구현 코드 및 수정분에는 **PolyForm Noncommercial License 1.0.0**을 적용한다.

해당 조건에 따라 비상업적 학술 연구, 교육, 실험, 코드 수정 및 재배포를 허용한다.

**상업적 목적의 사용은 허용하지 않으며, 별도의 사전 허락이 필요하다.**

자세한 사항은 다음 문서를 따른다.

- [프로젝트 LICENSE](LICENSE)
- [라이선스 적용 범위](docs/LICENSE_SCOPE.md)

### 9.2 제3자 코드

본 프로젝트는 Craftax, Craftax_Baselines, PureJaxRL, Gymnax 등의 기존 구현을 활용한다.

해당 코드와 원본 유래 부분에는 각각의 기존 저작권 및 MIT·Apache-2.0 라이선스가 적용된다.

프로젝트 자체 코드에 대한 비상업적 이용 제한은 제3자 원본 코드의 기존 이용 허가를 변경하지 않는다.

- [제3자 라이선스 및 출처](THIRD_PARTY_NOTICES.md)
- [저작권 및 수정 고지](NOTICE)

### 9.3 학습된 모델과 실험 자산

평가용으로 제공하는 PPO-RNN, Skill 및 분류 Head 체크포인트는 실제 학습 출처를 기록하고 있다.

모델 가중치는 코드의 라이선스와 별도로 관리하며, 이용 및 재배포 조건은 [모델 라이선스](models/LICENSE.md)에 따른다.

실험 결과 CSV와 연구 그림도 자체 코드의 라이선스가 자동 적용되는 자산으로 간주하지 않는다.

### 9.4 논문 게재 이후 공개 계획

현재 프로젝트는 논문 제출 및 심사를 고려하여 자체 코드의 상업적 이용을 제한하고 있다.

관련 논문의 게재가 승인되면 자체 구현 코드와 모델의 공개 범위를 재검토하고, 권리를 보유한 자산에 대해 MIT License 등 보다 자유로운 이용 조건으로 확대할 예정이다.

단, **논문 Accept 또는 게재만으로 기존 라이선스가 자동 변경되는 것은 아니다.** 변경된 이용 조건은 별도 라이선스 파일 및 공지를 통해 적용한다.

현재의 공개 상태와 범위는 [공개 현황](docs/PUBLICATION_STATUS.md)에 정리한다.

---

## 10. 참고 및 인용

본 프로젝트의 환경과 기본 강화학습 알고리즘은 기존 공개 연구를 기반으로 한다.

기존 연구와 자체 구현 부분의 출처는 아래 문서에 정리하였다. 연구 내용을 학술적으로 인용할 경우 원본 Craftax 논문과 해당 프로젝트의 연구 결과를 적절히 인용해 주기를 요청한다.

[관련 연구 및 참고문헌](docs/REFERENCES.md)

---

Copyright (c) 2026 Gyeom Kim.
