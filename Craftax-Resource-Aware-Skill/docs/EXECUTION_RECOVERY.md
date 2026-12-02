# 실행 중 설비 복구 재현

공개 커밋 `e6a797a4157bf25a6d8bfd0793c7d40c2224a3ad`의 PPO·Skill 체크포인트와 환경 소스를 사용한다. A는 기존 AUTO, B는 실행 중 설비 접근·배치 복구만 추가한 조건, C는 자원 공급과 후속 도구 지원을 포함한 전체 복구다. 평가는 조건당 512게임이며 다이아 안내를 동일하게 비활성화했다. 평가 월드와 RNG는 [프로토콜](../experiments/execution_recovery/PROTOCOL.md)에 있다.

## 실행

프로젝트 루트에서 Windows x64 CPU와 Python 3.11을 사용한다. 검증한 버전은 Python 3.11.18, JAX 및 jaxlib 0.6.2다. 첫 패키지 설치에는 인터넷이 필요하다.

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-repro.txt -c requirements-followup.lock
& $py -B reproduce_followup.py verify
& $py -B reproduce_followup.py quick
& $py -B reproduce_followup.py full
```

`quick`은 실제 복구가 포함된 96게임을 실행한다. `full`은 조건당 512게임과 19개 대응 분기 재생을 실행한다. 각각 `experiments/team_quick_*`, `experiments/team_full_*`에 결과를 기록한다. `comparison.json`의 `mismatches`로 기준 결과와 비교한다. Raw Return은 절댓값 1e-6을 허용하고 다른 필드는 일치 여부를 직접 비교한다. 기존 공개 평가의 명령은 [기존 실행 가이드](EXECUTION_GUIDE.md)에 있다.

## 결과

| 지표 | 기존 AUTO | 설비 복구만 | 전체 복구 |
|---|---:|---:|---:|
| 완료 / 호출 | 127 / 159 | 145 / 159 | 201 / 207 |
| 호출당 완료율 | 79.87% | 91.19% | 97.10% |
| 평균 Raw Return | 14.35781 | 14.39297 | 14.62148 |
| 외부 개입 행동 | 752 | 578 | 1,529 |

A와 B는 같은 159게임에서 스킬을 호출했다. B−A의 평균 Return 차이는 +0.03516점이며, 모델별 대응 평균의 95% t 구간은 [+0.01226, +0.05805]다. 외부 개입 행동은 23.1% 감소했다. C의 추가 효과는 자원 공급과 후속 지원을 포함한 결합 결과다. 앞선 4,096게임 주 평가와 1,024게임 AUTO 대조는 별도의 평가다.

- [전체 보고서](../experiments/execution_recovery/REPORT_KO.md), [1,536게임 CSV](../experiments/execution_recovery/episodes.csv), [대응 통계](../experiments/execution_recovery/statistics.csv)
- [실행 구조 그림](../assets/execution_recovery_overview.png), [실제 대응 궤적 그림](../assets/execution_recovery_paired_trajectories.png), [분기 사례](../experiments/execution_recovery/branches.csv)
- [자원 조건 감사 CSV](../experiments/execution_recovery/resource_gate_audit.csv). 설치 비용 추정 벡터와 관측된 자원별 누적 감소량은 120건 중 59건에서 일치했다. 성공한 작업대 재사용 사례 3건에 AUTO를 사후 적용하면 2건 보류, 1건 승인이다. 전체 기록의 상태 구성 성공 104건 중 자원 요건으로 보류된 것은 38건이다. 이는 저장된 시작 관측에 대한 분석이며 정상 게임의 보류율과 분모가 다르다.
- [동작 코드 감사](../experiments/execution_recovery/CODE_AUDIT.md)와 [라이선스 안내](LICENSE_SCOPE.md)
