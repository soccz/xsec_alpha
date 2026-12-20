# xsec_alpha — Cross-Sectional Crypto Ranking System

gan_t(절대 수익률 예측)에서 실패한 교훈을 바탕으로,
**크로스섹션 상대 랭킹**으로 전환한 크립토 트레이딩 연구 프로젝트.

## 현재 위치와 기록의 역할 (2026-09-30)

- [개발일지](https://soccz.github.io/projects/xsec-alpha/#development-journey): 실패한 가설, 부분 성공, 기각·보류한 선택과 그 이유를 시간순으로 보존한다. 9월 보강은 전달·기록 안정성과 고정 실험의 가동이며, 정확도나 수익성 개선의 입증이 아니다.
- [대시보드](https://soccz.github.io/projects/xsec-alpha/dashboard/): 개발일지의 질문에 대응하는 현재 추천·비용·관찰 성과·실험 진행·오류 근거를 표시한다. 과거 판단을 최신 집계로 덮어쓰지 않는다.
- 이 저장소: 구현과 테스트, [고정 SHORT 실험 규약](docs/prospective_experiment.md), [종료 기준과 후속 방향](docs/validation_direction.md)을 버전 관리한다. 비밀값·운영 원장·모델 바이너리는 공개 소스에 포함하지 않는다.

정상 회차 보고는 한국시간 02·08·14·20시 분석 완료 후 전달하며, 조건 미달은 비실행 참고 후보로 구분한다. SHORT 고정 실험은 60회 모두 평가해 9월 23일 **효과 판단 보류(inconclusive)**로 종료했다. 모델−반전 차이 +0.500%p, 사전등록 95% 구간 −0.235~+1.318%p이며 실제 체결 수익이 아니다. 기존 LONG 관찰과 합산하거나 같은 실험을 유의할 때까지 연장하지 않는다.

[국면별 관찰 규약](docs/regime_observation.md): 9월 30일 14:00 KST 회차부터 별도 미래 관찰을 시작한다. 상승·하락 × 고변동·저변동을 추천 시점에 기록하고 모델과 반전 기준선을 같은 조건으로 비교한다. 주간 검토는 이미 평가된 최근 90일만 사용한다. **현재 추천 정책, 자동 전략 교체 금지, LONG 실행 0은 유지한다.** 국면 효과나 정확도 향상은 아직 입증되지 않았다.

[완료된 60회 분석](docs/completed_trial_analysis.md): 평균·꼬리 손실·종목 기여·시간/국면별 차이와 필요 표본을 재현 가능한 도구로 계산했다. 모델 평균 +0.2104%지만 가장 좋은 3회를 뺀 평균은 -0.4048%다. 사후 진단이며 원래 `inconclusive` 판정은 유지한다. [국면 전환 파일럿](docs/rotation_followup.md)은 후속 구현으로 독립 원장·진입 전 비중 기록·정산·동일 디스크 복원·자동 종료까지 연결했다. **연구용 비교만 수행하고 실제 추천은 변경하지 않는다.** 등록 시각과 진행 상태는 대시보드의 별도 파일럿 항목에 표시한다.

[9월 30일 FREEZE 진단](docs/ic_incident_20260930.md): 저장 예측과 원시 가격으로 두 회차의 음수 IC를 확인했고, 직전 모델·종목 구성·결측·국면·손실 집중도를 따로 비교했다. 과거 IC 재계산 값이 로드 시점에 따라 달라지는 구조도 재현했다. **게이트는 유지**하고 앞으로 신호 생성·IC 측정의 원래 입력과 점수를 각각 불변 진단 문서로 남긴다. 성능 개선을 입증했다는 뜻은 아니다.

[저장 예측 자동 성적표](docs/forecast_audit.md): 원본 점수의 원시 가격 채점, 기존 IC 대조, 누락·실패 기록, Telegram 원본 해시 연결, 동일 디스크 복원 검증을 10분 감독 서비스에 연결했다. Bitget 진입·종료 호가와 같은 종목군·모델/운영 선택 차이도 미래 관찰한다. **실제 체결 수익 검증이나 기존 게이트 교체는 아니다.**

[선정 경로·금액별 거래소 관찰](docs/execution_diagnostics.md): 실제 추천의 버퍼·게이트 경로를 재현하고, 100·500·1,000 USDT 가정의 호가 잔량과 공개 확정 펀딩 이력을 별도 미래 규약으로 자동 수집한다. 잔량 부족·정산 경계·수집 실패를 보존하며, 펀딩 정산율을 실제 계좌 손익에 합치지 않는다.

[운영 마무리·성적표 전환 기준](docs/operating_acceptance.md): 첫 실제 회차의 종결·복원·공개 데이터 수신을 연결하고, 수집 우선 저장·프로세스 중단·336회 부하를 검증한다. 기존 IC와 원본 IC의 같은 회차 판단을 비교하되 운영 게이트는 자동 전환하지 않는다.

운영 복구: 종료 실험 원본을 봉인한 뒤 GitHub 게시를 개인 작업 폴더와 분리했다. 디스크·백업·게시 시각을 점검하고 장애·복구를 중복 억제해 알린다. **9월 30일 운영자 선택으로 별도 디스크 백업을 기본 비활성화**했다. 20TB 작업 디스크의 가격 DB 사본, 종료 실험 묶음 및 국면 원장 사본은 계속 검증한다. 동일 디스크 사본은 파일 손상·실수 복구용이며 **디스크 자체 고장에는 대비되지 않는다.**

아래 초기 설계와 과거 수치는 당시 개발 기록이다. 현행 계약은 후반 운영 규약과 위 문서가 우선한다. 개발일지의 후속 기록은 **질문 → 당시 근거 → 반증·문제 → 선택과 포기한 대안 → 확인한 것 → 남은 한계**를 함께 남긴다.

---

## 연구 일지

### 1. 출발점 — gan_t에서 배운 것

gan_t는 CVAE/GAN 기반 절대 수익률 예측 시스템이었다.
90일 백테스트 Sharpe 0.17 (랜덤과 구분 불가), 스크리너(55.8%) > 모델(53.1%).

**근본 문제:**
| 문제 | 증거 |
|------|------|
| 3h AC=0.025 (노이즈) | 예측 불가능한 timescale에서 학습 |
| KL=0 (posterior collapse) | CVAE 잠재공간 미사용 |
| fillna(0) | RSI=0, volatility=0 불가능 값 |
| train ⊃ test (100% overlap) | 모든 메트릭 무효 |
| confidence 상수 출력 | position sizing에 정보 없음 |
| 98% short + short 차단 | 실행 가능한 추천 거의 0 |

**핵심 교훈:** 절대 수익률 예측은 BTC 베타에 종속된다. 상대 랭킹으로 가야 베타 노이즈가 상쇄된다.

---

### 2. 설계 결정

| 항목 | gan_t | xsec_alpha |
|------|-------|------------|
| 예측 타겟 | 절대 수익률 | residual return (coin - beta × BTC) |
| 모델 | CVAE + GAN | XGBoost/LGBM/Ridge 앙상블 |
| 검증 | 22h 백테스트 루프 | IC 먼저, holdout, walk-forward 순서 |
| 정규화 | per-market MinMax | per-timestamp 크로스섹션 z-score |
| 결측치 | fillna(0) | ffill only, 첫 480행 drop |
| train/test | 100% overlap | temporal holdout 20% 분리 |

---

### 3. 유니버스 필터 — 현실적 신호 검증

IC를 전체 200+ 코인에서만 보면 극저유동성 코인에서만 나오는 환상적 신호를 잡을 수 있다.
그래서 **24h 거래대금 상위 100개**를 활성 유니버스로 고정하고, 학습/holdout/walk-forward/live 추천 5개 경로에 공통 적용했다.

- full universe → top100 → top50으로 줄여도 핵심 팩터 IC가 유지됨을 확인
- `config.Data.LIQUIDITY_TOP_N = 100`으로 한 곳에서 제어
- 공통 helper: `build_top_liquidity_universe_index()` in `data/features.py`

---

### 4. 팩터 설계 및 IC 측정

Upbit 200+ KRW 코인에서 8개 팩터를 계산하고, 활성 유니버스(top100)에서 IC를 측정했다.

**IC 결과 (120일, top100, 6h horizon):**
| 팩터 | Mean IC | t-stat | 해석 |
|------|---------|--------|------|
| kimchi_inv | +0.1663 | 높음 | 김프가 낮은 코인 선호 |
| binance_lead_1h | +0.1139 | 높음 | 글로벌 가격 선행 |
| volatility_inv_24h | +0.1045 | 높음 | 저변동성 우위 |
| reversal_1h | +0.0952 | 유의 | 1h 낙폭 반등 |
| reversal_4h | +0.0901 | 유의 | 4h 낙폭 반등 |
| order_flow_bear | +0.0615 | 유의 | 매도압 후 반등 |

- 전반/후반 half-split에서 전부 [STABLE]
- top50 유동성으로 줄여도 핵심 팩터 유지

**팩터 부호 정리:**
- 기존 `momentum_1h/4h` → `reversal_1h/4h` (부호 반전, 양의 IC 방향)
- 기존 `order_flow_bull` → `order_flow_bear` (부호 반전)
- 모델 wrapper에 legacy 호환 유지 (구 pickle도 동작)

---

### 5. Horizon 선택 — 1h vs 6h

`ic_decay.py`로 1h~48h IC를 측정한 뒤, 1h와 6h를 후보로 선정.

**1-bar lag falsification:**

| 지표 | 1h lag=0 | 1h lag=1 | 6h lag=0 | 6h lag=1 |
|------|----------|----------|----------|----------|
| Holdout IC | +0.307 | +0.081 | +0.197 | +0.109 |
| WF IC | +0.299 | +0.082 | +0.189 | +0.093 |
| WF Sharpe(net) | +98.3 | +14.3 | +21.2 | +10.8 |
| Holdout gate | PASS | **FAIL** | PASS | **PASS** |

**판정:** 1h는 lag 1바에서 IC가 74% 꺾임 → 마이크로스트럭처 의존으로 판단, **기각**.
6h는 lag=1에서도 holdout gate 통과 → **6h 유지**.

---

### 6. 포트폴리오 구조 실험

6h + lag=1 + buffer=10 + short cost 10bps 기준으로 구조별 비교:

**Holdout (net spread / 6h period):**
| 구조 | Net spread | Top-bottom gap z |
|------|-----------|-----------------|
| L/S 20/20 | +0.0034 | +2.19 |
| L/S 10/10 | +0.0052 | — |
| L/S 5/5 | +0.0081 | +4.16 |
| Short-only 5 | +0.0069 | — |

**Walk-forward (180일, short cost 10bps):**
| 구조 | Sharpe(net) | Total return | Win rate |
|------|-------------|-------------|----------|
| L/S 20/20, buffer 10 | +7.78 | +89.7% | — |
| L/S 5/5, buffer 10 | +9.95 | +789.6% | — |
| Short-only 5, buffer 10 | +10.07 | +910.4% | — |

> 주의: 이 숫자들은 액면 그대로 믿으면 안 된다. 특히 short-only 5의 +910%는
> 소수 극단 이벤트 의존 가능성이 있고, Sharpe 10은 현실에서 나오지 않는 수준이다.

---

### 7. Short 비용 민감도

| short cost | Sharpe(net) | Total return | 손실 윈도우 |
|-----------|-------------|-------------|------------|
| 0 bps | +11.18 | +156% | 0/6 |
| 10 bps | +7.25 | +83% | 2/6 |
| 20 bps | +3.33 | +31% | — |

- 10bps만 넣어도 6개 윈도우 중 2개가 음수로 전환
- 수익이 사실상 전부 short leg에서 발생 (avg long return = -0.04%)

---

### 8. 종목 집중도 감사

Short-only 5 walk-forward에서 종목별 기여도를 분석:

- Short 쪽 distinct name: **136개** (소수 독식 아님)
- Top1 net 기여 비중: 4.9%, Top5: 19.2%, Top10: 32.3%
- 20회 이상 반복 선택: 26개, 40회 이상: 3개
- 최악 단일 포지션: 한 캔들 +33.4% 역행 → -6.7% net contribution

**결론:** "두세 개 코인 독식"은 아니지만, tail-heavy short basket.

---

### 9. Regime 분석

BTC 7d return × 7d vol로 4구간 분류:

| Regime | n | IC | Gross | Net (10bps) | Hit |
|--------|---|-----|-------|-------------|-----|
| bear_highvol | 104 | +0.108 | +0.0045 | +0.0028 | 67.3% |
| bear_lowvol | 107 | +0.091 | +0.0037 | +0.0020 | 52.3% |
| bull_highvol | 68 | +0.085 | +0.0031 | +0.0014 | 60.3% |
| bull_lowvol | 57 | +0.077 | +0.0021 | +0.0004 | 57.9% |

- bull_lowvol이 가장 취약 (short cost 올리면 음수)
- 180일 데이터에 강한 추세장(|BTC 30d| >= 30%)이 거의 없음 (0.6%)

---

### 10. Long 실행 가능성 검증 — 첫 시도와 실패

같은 계약(6h, lag=1, buffer=10)에서 long-only 5를 테스트:

| 지표 | Long-only 5 |
|------|------------|
| Holdout IC | +0.1087 |
| Holdout net spread | +0.0013 |
| WF Total return | **-18.72%** |
| WF Sharpe(net) | **-0.78** |
| WF Max drawdown | -33.84% |
| 음수 윈도우 | 3/6 |

**판정:** IC는 있지만 long-only로 수익 전환 실패. 현재 모델은 **short 신호 전문**.

---

### 10-1. Long 전용 모델 연구 — v1 (momentum/trend 접근)

short 모델이 short 전문이므로, **long은 완전히 별도 모델로 분리**하기로 결정.

**v1 설계 가설:** "short 모델이 역추세(reversal)라면, long 모델은 순추세(momentum/trend)로 가야 한다."

v1 팩터 세트:
- momentum_12h, momentum_24h, breakout_24h, volume_surge_6h
- bullish_order_flow, volatility_inv_24h, binance_lead_1h

BTC 레짐 게이트 추가: bull(BTC 7d > 0%, 30d > -10%)일 때만 long 모델 활성.

**v1 holdout 결과:**
| 지표 | 값 |
|------|-----|
| Holdout IC | +0.1766 |
| t-stat | 5.99 |
| Hit rate | 72.7% |
| pred_std | 0.0027 (경고: 근상수 예측) |

겉으로는 좋아 보였다. **하지만 13개 에이전트 다각도 감사에서 심각한 문제 발견:**

---

### 10-2. 다각도 감사 — v1의 근본 결함 발견

**20+ 에이전트, 4라운드 검증** 결과:

**1) 모멘텀 IC가 전 구간에서 음수:**
| 팩터 | 6h | 12h | 24h | 48h | 72h |
|------|-----|------|------|------|------|
| momentum_12h | -0.080 | -0.074 | -0.082 | -0.070 | -0.059 |
| momentum_24h | -0.071 | -0.068 | -0.065 | -0.055 | — |
| relative_strength_6h | -0.093 | -0.073 | -0.068 | -0.058 | -0.048 |
| vol_weighted_mom_6h | -0.085 | -0.068 | -0.062 | -0.052 | -0.039 |

**어떤 호라이즌에서도 모멘텀 IC가 양수로 전환되지 않았다.** Bull 레짐에서도 크립토는 단기 mean-reversion이 지배적.

**2) 모델이 자동으로 부호를 뒤집고 있었음:**
- Ridge가 음수 IC 팩터에 음수 계수를 부여 → 사실상 reversal 신호로 사용
- "long 모델"이라고 불렀지만 실체는 "bull 레짐 한정 reversal 모델"

**3) Long leg는 사실상 작동 안 함:**
- Backtest long hit rate: **43.6%** (동전 던지기보다 나쁨)
- 수익의 **90.5%가 short leg**에서 발생
- Long avg return: +0.0008/period (거의 제로)

**4) 콜리니어리티:**
- momentum_12h × momentum_24h: r=0.633
- momentum_12h × breakout_24h: r=0.636
- 3개 팩터가 사실상 같은 정보를 중복 표현

**5) pred_std 문제:**
- pred_std=0.0027 (top5-bottom5 gap이 1.03%에 불과)
- 원인은 정규화가 아니라 **피처 예측력 부재** (R²=1%)
- alpha를 1.0→0.01로 바꿔도 계수가 동일

**핵심 결론:**
> "long이 안 되는 게 아니라, short 철학의 변형판을 long에 얹은 것이 문제였다."

---

### 10-3. 대안 팩터 탐색 — "조용한 코인이 터진다"

10개 대안 팩터를 bull 레짐 + top100에서 측정한 결과, **range_contraction_12h**가 발견됐다.

**IC > +0.05 달성 팩터 (long 시그널로 유효):**
| 팩터 | 6h IC | 12h IC | 24h IC | 해석 |
|------|-------|--------|--------|------|
| **range_contraction_12h** | +0.109 | +0.137 | **+0.179** | 고저폭 압축 → 폭발 전 횡보 |
| volatility_inv_24h | +0.112 | +0.144 | +0.168 | 저변동성 프리미엄 |
| binance_lead_1h | +0.117 | +0.088 | +0.064 | 글로벌 선행 (단기) |
| reversal_1h | +0.102 | +0.078 | +0.062 | 단기 딥 매수 |
| reversal_4h | +0.094 | +0.073 | +0.062 | 중기 딥 매수 |

**IC < 0 탈락 팩터:**
| 팩터 | 결과 |
|------|------|
| dip_from_7d_high | 추가 하락 예측 |
| upside_capture_24h | 과열 신호 |
| recovery_speed_6h | 이미 반등 완료 |

**range_contraction_12h 안정성 검증 (4분기 split):**
| 구간 | 6h IC | 12h IC | 24h IC |
|------|-------|--------|--------|
| Q1 | +0.097 | +0.113 | +0.155 |
| Q2 | +0.102 | +0.122 | +0.193 |
| Q3 | +0.095 | +0.136 | +0.170 |
| Q4 | +0.141 | +0.178 | +0.198 |

4개 분기 전부 양수, 모든 호라이즌에서. Rolling 7d 최솟값도 양수. 운이 아님.

**콜리니어리티 체크:**
- range_contraction × vol_inv: r=**0.785** → 둘 다 "조용한 코인"을 측정, 하나만 남겨야 함
- range_contraction IC가 더 높으므로 채택, vol_inv 제거
- 나머지 쌍(reversal_1h × reversal_4h = 0.411, reversal_1h × binance_lead = 0.414)은 허용 범위

---

### 10-4. Long v3 — compression + reversal 모델

**설계 원칙:**
- 모멘텀/트렌드 팩터 전부 제거 (전 호라이즌 음수 IC)
- range_contraction이 핵심 (IC +0.179, 4분기 안정)
- reversal은 bull 레짐에서도 양수 IC → 유지
- 호라이즌 12h (range_contraction이 12h에서 더 강하고, 24h는 holdout 시점 부족)

**v3 팩터 세트 (4개):**
| 팩터 | IC (12h, bull) | 역할 |
|------|---------------|------|
| range_contraction_12h | +0.137 | 고저폭 압축 → 다음 폭발 |
| reversal_1h | +0.078 | 단기 딥 매수 |
| reversal_4h | +0.073 | 중기 딥 매수 |
| binance_lead_1h | +0.088 | 글로벌 선행 |

**4모델 비교 (holdout, 12h horizon):**
| 모델 | IC | t-stat | Net spread | Pred std |
|------|-----|--------|------------|----------|
| Ridge | +0.1835 | 3.16 | +0.0198 | 0.0031 |
| XGBoost | +0.1677 | 3.61 | +0.0115 | 0.0059 |
| LightGBM | +0.1787 | 4.56 | +0.0195 | 0.0050 |
| **Ensemble** | **+0.2158** | **4.24** | **+0.0238** | 0.0034 |

**Ensemble(Ridge+LightGBM) 채택.**

**v3 vs v1 비교:**
| 지표 | v1 (momentum) | v3 (compression) |
|------|--------------|------------------|
| 팩터 설계 | 순추세 (IC 전부 음수) | 압축+반전 (IC 전부 양수) |
| Ridge 계수 부호 | 혼재 (모델이 반전시킴) | **전부 양수** (설계=결과 일치) |
| Long hit rate | 43.6% | **52.6%** |
| Long vs Random | 미측정 | **73.8%에서 초과** (p<0.0001) |
| Holdout IC | +0.1766 | **+0.2158** |

**Long vs Random 검증 (122기간):**
- 모델 top5 vs 랜덤 5: 초과수익 +0.57%/period
- 73.8%의 기간에서 모델이 랜덤 초과
- t-stat=7.34, p<0.0001
- Long 모델이 랜덤보다 유의미하게 나음

---

### 10-5. Long 모델 현재 상태 — watch 유지

**확인된 것:**
- v3 설계와 결과가 일치한다 (계수 전부 양수, IC 전부 양수)
- Bull 레짐에서 랜덤 대비 유의미한 long 선택 능력
- Short 모델과 독립적인 12h cadence로 운영 가능

**아직 부족한 것:**
- Holdout 11~22 시점 (6일) — 60+ 필요
- pred_std=0.0034 — 피처 예측력 한계 (R²=1%)
- Long hit rate 52.6% — 유의미하지만 strong은 아님
- Long contribution 18% — 수익 대부분은 여전히 short leg

**승격 조건 (config에 명시):**
- holdout >= 60 timestamps
- pred_std >= 0.01
- long-only IC > 0

**EXECUTION_MODE = "watch"** — 스코어링하고 CSV/텔레그램에 WATCH_LONG으로 기록하되, 실제 매매 신호로는 올리지 않음. 조건 충족 시 `config.py`에서 `"long_only"`로 전환.

**핵심 교훈:**
> "크립토에서 bull 레짐이라도 단기(6h~72h) 모멘텀은 mean-reversion에 밀린다.
> Long 신호는 '올라갈 코인'이 아니라 '조용해진 뒤 터질 코인'에서 나온다."

---

### 11. Tradability 검증

Bitget USDT perp 공개 API로 실제 숏 가능 여부 확인:

- Bitget 542개 USDT perp 중 WF short 후보 136개와 대조
- 이름 기준 커버리지: **93.4%** (127/136)
- Net contribution 기준 커버리지: **90.0%**
- 비상장: ARDR, TFUEL, QKC, STRAX 등 소수

---

### 12. 연구 루프를 닫는 결정

여기까지 오는 동안 반복된 패턴이 있었다:

1. IC 측정 → "좋다, 하지만 유니버스 확인하자"
2. 유니버스 확인 → "좋다, 하지만 horizon 비교하자"
3. Horizon 비교 → "좋다, 하지만 lag 테스트하자"
4. Lag 통과 → "좋다, 하지만 short cost 넣자"
5. Short cost 통과 → "좋다, 하지만 포지션 수 줄이자"
6. 포지션 줄임 → "좋다, 하지만 종목 집중도 보자"
7. 집중도 괜찮음 → "좋다, 하지만 tradability..."

**인식:** 이건 끝이 없다. 검증을 더 하면 할수록 새로운 "하지만"이 나오고, 실제로는 아무것도 결정하지 않고 있다. 백테스트로는 절대 답할 수 없는 것들(실제 슬리피지, 체결률, 펀딩비 변동)이 있고, 그건 라이브에서만 알 수 있다.

**결정:** 연구 루프를 닫고, tradability만 확인한 뒤 소규모 라이브 프로브로 검증 모드를 전환한다. 더 많은 백테스트보다 작은 라이브 프로브가 더 정보가 크다.

---

### 13. 현재 결론

**확인된 것:**
- 크립토 크로스섹션에서 떨어질 코인을 골라내는 신호가 존재한다 (6h, lag=1 IC +0.09)
- 핵심 팩터: kimchi_inv, binance_lead, volatility_inv, reversal 계열
- top100 유니버스, 전반/후반 split에서 안정적
- Bitget에서 실제 숏 가능

**아직 모르는 것:**
- 실전 슬리피지, 체결률, 펀딩비 변동에서 살아남는지
- 강한 상승장에서 short-only가 버티는지
- 실제 net PnL이 양수인지

**현재 판단:**
> "신호는 찾았다. 하지만 그걸로 수익을 내는 포트폴리오 구조는 아직 증명 안 됐다."

---

### 14. 라이브 프로브 계약 (historical · 2026-04-14)

> 아래 표는 최초 프로브 계약 기록이다. 현행 집행 계약은 §14-bis/§14-ter가
> 우선하며, LONG 실행·추천 원장은 0건, 조건부 비실행 WATCH 알림은 최대 1건이다.

| 항목 | Short 모델 | Long 모델 |
|------|-----------|-----------|
| 분석 데이터 | Upbit KRW (200+ 코인) | 동일 |
| 활성 유니버스 | 24h 거래대금 top 100 | 동일 |
| 실행 대상 | Bitget USDT perp tradable | 동일 |
| Horizon | **6h** | **12h** |
| 모델 | Ensemble (Ridge + LightGBM) | Ensemble (Ridge + LightGBM) |
| 팩터 | reversal, volatility_inv, kimchi_inv, binance_lead, order_flow_bear | range_contraction, reversal_1h/4h, binance_lead |
| 포지션 | **SHORT 5 (실행)** | **WATCH LONG 5 (관찰)** |
| 리밸런싱 | 매 run (6h마다) | 12h마다 (11:00/23:00 UTC) |
| 오프사이클 동작 | 새로 스코어링 | 이전 포지션 carry |
| 레짐 게이트 | 없음 (전 레짐 실행) | BTC 7d > 0% AND 30d > -10% |
| EXECUTION_MODE | short_only | **watch** (승격 조건 충족 전까지) |

**관측 인프라:**
- `output/recommendation_ledger.csv` — 만기 포지션 실현 손익 자동 누적
- `output/ic_history.json` — short 6h IC 추적
- `output/ic_history_long.json` — long 12h IC 추적 (bull 레짐만)
- 텔레그램: 이전 추천 성적표 + SHORT 5 실행 + WATCH LONG 5 참고

**Long 승격 조건 (config.py에 명시):**
- holdout timestamps >= 60
- pred_std >= 0.01
- long-only IC > 0
- 충족 시 `LongModel.EXECUTION_MODE = "long_only"`로 전환

---

### 14-bis. 🔒 사전등록 시한부 재계약 (2026-07-11 비준 — 판정 전 수정 금지)

**배경:** §14 프로브 계약(2026-04-14, "2~4주 후 계속/조정/중단 결정")이 판정 없이 12주 초과.
2026-07-11 사용자 비준으로 아래와 같이 시한부 재계약한다. (22tb/DECISIONS.md 보드 등재)

- **WATCH_LONG: KILL 확정 (2026-07-11).** 근거: 30d 실현 net −0.22%/trade·승률 45.3%로
  §14 승격 전제(long IC>0 → 실행 승격)와 실측이 모순. 집행 = `config.Portfolio.LIVE_WATCH_LONG_N`
  고정값 0 (실행/추천 픽·recommendation ledger 중지, 환경변수 우회 불가). §14의 "Long 승격 조건"은 폐기 —
  부활은 새 사전등록 + 코드 변경으로만. 2026-08-03 감사 후에는 `ic_gate` policy block과
  최종 long-pick limit 모두가 0건을 강제하며, health snapshot은 raw WARN/실현성과와
  execution `BLOCKED`를 함께 표시한다.
  - **거버넌스↔런타임 간극:** 7월 11일 N=0 결정은 문서/설정에 기록됐지만,
    LONG 전용 모델 override가 최종 한도를 다시 늘리는 경로를 당시에 막지 못했다.
    그 결과 7월 11일 이후 `WATCH_LONG` 205건이 ledger에 남았다. 이는 KILL 이전
    성과로 재해석하지 않고 집행 결함으로 보존한다. 8월 3일 수정은 최종 한도와
    IC policy block 두 곳에서 0건을 강제한다.
- **SHORT: 판정일 2026-09-01 (prelude와 동일 일자). UNDECIDED 불허.**
  - **GO(유지) 기준 — 전부 충족:**
    1. 재계약 구간(2026-07-11~09-01) closed per-trade mean net > 0
    2. 프로브 누적(04-14~) per-trade mean net > 0 AND clustered 95% CI 0 제외
    3. 구간 내 ic_gate SHORT의 FREEZE/LIQUIDATE 무발동 (발동 시 사유 해소 증빙 필수)
  - **미달 시 KILL:** 타이머 3종(alpha/measure/retrain) 정지 + 아카이브. 측정 인프라 존치 여부는 판정 세션에서.
  - **조기 KILL:** 프로브 누적 mean net < 0 전환 시 즉시.
  - **승격(자본 확대·자동 실행)은 GO와 별개 안건:** 실체결 기록(사용자 fills) ≥ 20건으로
    신호가격↔체결가격 갭(슬리피지·펀딩비)을 실측하기 전에는 상정 금지 — 현 net +0.22%는 비용 가정치.
- **데드맨스위치:** 09-01에 사람이 판정 안 해도 위 기준으로 자동 판정 (계산은 recommendation_ledger.csv
  기계 채점으로 가능). 판정 결과와 무관하게 이 블록 자체는 판정 전 수정 금지.

---

### 14-bis 판정 기록 (2026-10-04 — 판정일 09-01에서 33일 지연)

> 위 §14-bis 블록은 수정하지 않았다. 이 절은 그 판정 결과와 집행 범위를 사후에 기록한다.

- **판정: KILL** (사용자 승인 2026-10-04).
  - 기준1(재계약 구간 net > 0): 통과. actionable +0.401%, 전체 SHORT +0.584%.
  - 기준2(누적 net > 0 AND clustered 95% CI 0 제외): 행 정의가 미확정이라 결과가 갈린다.
    actionable +0.199%(CI [−0.039%, +0.436%])는 실패, 전체 +0.282%(CI [+0.013%, +0.551%])는 통과. 두 값을 함께 기록한다.
  - 기준3(구간 내 ic_gate SHORT FREEZE/LIQUIDATE 무발동): **실패.** 08-07~09-01에 FREEZE 9회와 LIQUIDATE 3회가 발동했고, 사유 해소 증빙은 없다. 이것이 판정의 확정 사유다.
  - 참고: 판독 잡음(SE 약 0.10~0.125)을 감안하면 기준3을 통과할 확률은 사전에 약 4×10⁻⁶(추정)이었다.
    이는 기준 설계의 결함으로 기록하되, 판정 결과를 GO로 재해석하지 않는다.
- **지연 경위:** 데드맨스위치가 README 조항으로만 있었고 코드로 구현되지 않아, 09-01 자동 판정이 일어나지 않았다.
  2026-09-30 감사에서 발견했고 2026-10-04에 판정했다.
- **판정 전 블록 편집 사실:** 2026-08-03 커밋 `753b176`이 사용자 요청으로 이 블록의 WATCH_LONG 문구(457~464행)를 편집했다.
  SHORT 기준과 데드맨 문구는 변경되지 않았다.
- **집행 범위 (부분 집행, 공개 편차):**
  - retrain: 정지. 주간 재학습을 `--dry-run`(학습·측정만 하고 승격하지 않음)으로 바꿔 6h/12h 운영 모델을 동결한다(systemd drop-in).
  - measure: 측정 인프라로 존치한다. 블록의 "측정 인프라 존치 여부는 판정 세션에서" 조항에 따른 재량이다.
  - alpha: **유지. 등록 문구와 다른 공개 편차다.** 사유는 두 가지다.
    1. 2026-09-30에 등록한 실험 3종(336회 국면 전환 파일럿, 국면 관찰, 원본 예측 감사)의 유일한 입력이 alpha 런이다.
    2. 사용자 요구 "매 런 코인 제안"(2026-09-07).
    텔레그램 SHORT는 "연구 프로브·우위 미입증" 상태로 계속 발송한다.
- **후속:** 국면별 다중 모델 선택(모델 동물원) 계약을 `docs/prereg/`에 별도로 사전등록한다.
  등록 전까지는 연구 프로브·우위 미입증 상태로 운영하며, 승격(자본 확대·자동 실행)은 상정하지 않는다.

---

### 14-ter. LONG 원천 성능 감사와 측정 계약 복구 (2026-08-03)

§14-bis의 KILL은 그대로 유지한다. 이번 작업은 LONG을 다시 켠 것이 아니라,
잘못된 낙관을 만들던 데이터·검증 계약을 먼저 고치고 다음 후보를 정직하게
관찰할 수 있게 만든 것이다.

**재현 결과:**

- 현행 `xsec_12h.pkl`, 정확한 11/23 UTC·next-open lag1·Bitget top5·비용 20bp:
  aligned IC `+0.1227` (23개 독립 슬롯)이지만, 레짐 활성 7개 슬롯의
  gross `-0.9968%`, net `-1.1796%`, hit `14.3%`.
- 새 Ensemble 재학습 후보: IC `+0.1219`, net `-1.5345%` → 자동 거부.
- Ridge 단독 후보: IC `+0.1225`, net `-1.3601%` → 자동 거부.
- 더 긴 8-fold strict WF에서도 현행 Ensemble net `-0.3162%`, 최선의 단순
  Ridge 후보 net `-0.1041%`. 순위 신호는 있으나 LONG 경제성은 아직 없다.

**복구한 계약:**

- Upbit 종목 간 고정 대기를 `1.1s → 0.15s`로 줄이고 전체 수집 순서를
  `Binance → Upbit`으로 바꿔, 추천 직전 가격 스냅샷 지연을 축소했다.
- BTC 7d/30d 레짐을 로그만 남기지 않고 실제 선택 단계에 강제했다. 30일
  컨텍스트를 480h warmup 뒤에 계산해 항상 NaN이 되던 경로도 warmup 전
  45일 컨텍스트로 교정했다.
- 학습은 live와 같은 `fillna(0)`/all-zero 제외를 사용하고, train label이
  holdout 시작에 닿지 않도록 horizon purge를 적용한다.
- live IC, 일일 WF, 재학습 승격을 unified production model·정확한 UTC anchor·
  next-open lag1·비중첩 슬롯으로 통일했다.
- 12h 모델 승격은 IC뿐 아니라 레짐 활성 슬롯 `>=10`과 Bitget top5 평균
  비용 후 net `>0`을 요구한다. 이는 shadow model 갱신 기준일 뿐 KILL 해제
  기준이 아니다.
- sigma calibration은 전체 60일 재스캔이 아니라 temporal holdout만 사용한다.
  현재 OOS 표본은 SHORT 4,600건, LONG 700건이다.
- `predictions_*.csv`의 11/23 UTC shadow top5에 `shadow_entry_price`와
  `entry_observed_at`을 저장하고, 만기 시 `long_shadow_ledger.csv`에 Upbit ticker
  proxy 기준 gross/net을 중복 없이 누적한다.

**조건부 강신호 WATCH 알림:** KILL은 자동실행과 추천 ledger를 0건으로
유지하되, 11/23 UTC 정규 12h 슬롯의 Bitget 거래가능 shadow top5 중에서만
최대 1개를 텔레그램 `LONG WATCH`로 보낼 수 있다. BTC 7d `>0` 및
30d `>-10%`, preflight 정상, 최근 IC 3개 모두 `>=0.05` + 최신 IC `>=0.10`,
OOS 캘리브레이션 `sigma>=2.0`, 방향 확률 `>=65%`, 기대수익 `>=+0.20%`,
6h/12h 상승 방향 합의,
과거 역신호(`⚠`) 아님을 모두 요구한다. 행은 항상 `actionable=false`,
포지션 크기 0이며 `latest.csv`/recommendation ledger에 추가하지 않는다.

**재활성화 조건:** 모델·top-N·threshold를 먼저 고정한 뒤 새로 쌓인 독립
12h shadow basket 최소 60개에서 평균 net `>0`, 시간 block-bootstrap 95% 하한
`>0`, 시간순 3개 fold와 허용 레짐 모두 net `>0`을 만족해야 별도 코드 변경으로
KILL 해제를 검토한다. 그 전에는 IC가 높아도 실행 LONG 0건이 정상이며,
위의 강신호 조건부 WATCH 알림은 KILL 해제로 간주하지 않는다.

---

### 14-quater. 추천 판정과 검증 기록 분리 (2026-09-07)

- 정상 운영 run은 추천이 없어도 텔레그램 상태 메시지를 보낸다. SHORT 추천과
  `actionable=false` WATCH를 구분하고, 동결 상태에서도 SHORT 표시/저장 수는
  최대 5개다. 기존 1σ 표시 하한과 방향 검사를 추천 원장에도 적용한다.
- 일시적인 텔레그램 전송 오류는 최대 3회 시도하며 API의 `ok`까지 확인한다.
  분석 중 예외도 오류 알림을 시도한다. 외부 API 장애 시 수신을 보장하는 영구
  재전송 큐는 아직 없으며, 전송 성공/미확인은 운영 로그에서 확인한다.
- 30일 SHORT 주 성과는 추천 당시 `actionable=true`인 기록만 집계한다.
  관찰 및 판정 불명 기록은 별도 집계하고, 텔레그램과 로컬 대시보드에는
  추천 묶음별 평균 모의 net을 표시한다. 이는 실체결 수익률이 아니다.
- 대시보드용 sigma 적중률은 현재 calibration의 값/표본 수/측정일을 사용한다.
  이는 양방향 sigma 구간 통계이며 SHORT 추천 적중률과 같지 않다.
- 새 추천과 예측 파일 및 만기 원장에 모델 SHA-256과 calibration 생성 시각을
  남긴다. 과거 기록의 누락값을 현재 모델 정보로 소급 채우지 않는다.
- 재학습 파이프라인은 두 모델, calibration, holdout 보고서를 임시 경로에서
  먼저 검증한 후 공개한다. 주요 운영 읽기 경로를 잠그고 이전 파일을 보관해
  교체 도중 실패나 프로세스 중단 시 다음 보호된 읽기 전에 복구한다.
- 1차 안정화에서는 운영 모델 재학습/교체, 승격 임계값 변경, LONG KILL 해제,
  외부 공개 대시보드 배포를 하지 않았다. 후속 GitHub 배포는 다음 절에 기록한다.
  이 안정화 작업 자체는 정확도 향상의 증거가 아니다.

후속 실험은 모델·선택 규칙을 먼저 고정한 뒤 새로 쌓인 예측으로 비교한다.
품질 조건을 적용한 보유 후보 교체 규칙 A/B, 저장 당시 예측을 이용한 IC,
Upbit/Bitget 가격과 평가 시각 정합성 검증은 아직 남아 있다.

### 14-quinquies. 회차별 코인 제안과 GitHub 연동 (2026-09-07)

- 상태 문구만 보내는 대신 매 정상 run에 코인 목록을 포함한다. 매매 추천이
  차단되어도 관찰 후보는 별도로 제공하되 추천 원장에 새 포지션을 만들지 않는다.
- 현재 순위를 계산하지 못하면 이전 후보의 원래 자료 시각을 표시한다. 기록도
  없으면 BTC/ETH를 시장 기준 종목으로만 표시한다. 어느 경우도 최신 모델 추천,
  새 기대수익률 또는 거래 가능성으로 위장하지 않는다.
- 제안과 전송 상태는 `output/latest_operator_report.json` 및
  `output/operator_reports/*.json`에 저장한다. API 수신 확인 전에는 `pending`이고,
  다음 회차가 오면 이전 미발송분을 `superseded`로 보관해 과거 메시지를 몰아서
  보내지 않는다. 6시간 이상 지난 미발송 신호는 참고용 목록으로 전환한다.
- 정상 run의 전송 실패는 최대 3회 즉시 시도한다. 추가 1분 재시도 타이머와
  systemd 실패 알림 연결은 2026-09-07 14:18 KST 설치했고, 반복 실행의
  `Result=success` 및 본 서비스의 `OnFailure` 연결을 확인했다. 매분 새 추천을
  생성하는 것이 아니라 최신 미전송 메시지만 재시도한다. 장애 시 실제 수신은
  네트워크와 Telegram API 복구에 달려 있다. 재설치·상태 확인 명령은 다음과 같다.

```bash
sudo bash deploy/install_telegram_reporting.sh
systemctl status xsec-telegram-retry.timer --no-pager
```

- GitHub 대시보드는 같은 제안 목록, 출처/시각, API 전송 상태 및 추천/관찰/판정
  불명 성과를 표시한다. 개별 종목·원장은 기존 암호화 데이터에만 포함하고 공개
  소개 페이지에는 집계만 제공한다.
- 정상 추천 및 모델 승격 후 같은 GitHub 발행 경로를 사용한다. 자동 커밋은
  생성된 JSON 네 파일로 제한한다. 다른 staged 변경은 거부하고, 원격이 앞선
  상태에서 작업 트리가 더러우면 자동 stash 없이 배포를 보류한다.
- GitHub Pages 배포: `69c842fca`, Actions `34085699432` 성공.
  2026-09-07 14:05 KST 정규 run의 코인 5개 제안은 Telegram API 수신 확인을
  받았고, 같은 데이터가 GitHub 대시보드에 반영됐다.

### 14-sexies. 고정 모델 전향 검증 (2026-09-07)

운영 모델을 바꾸지 않고 별도 복사본으로 앞으로의 예정 회차 60개를 관찰한다.
같은 종목군에서 모델 하위 5개, 단순 4h 반전 팩터 하위 5개, 전체 평균 SHORT를
비교한다. 예측은 먼저 저장하고, 다음 정시의 Upbit 원시 시가부터 6h 결과를
나중에 연결한다. 과거 성과 소급 편입·가격 채우기·누락 종목 대체는 금지한다.

`output/prospective/ledger.sqlite`에는 사전등록 조건, 당시 입력·모델 민감도,
비교 후보, 실제 운영 추천 상태 및 이후 결과가 별도로 남는다. GitHub 암호화
대시보드에 진행률과 기준선 차이를 표시한다. 미완결 표본에는 통계 판정을 보류하며,
60회 모두 유효해도 자동 승격하지 않는다. 운영 버퍼·게이트를 적용하지 않는
**순위 아이디어 관찰 실험**으로, 실제 매매 성과나 정확도 향상의 증거와 구분한다.

상태: `python scripts/prospective_experiment.py`. 상세 조건과 출처는
[고정 모델 실험 규약](docs/prospective_experiment.md)을 참고한다.

별도 10분 감시 프로그램이 회차 누락·만기·버전 일치와 원장 이중 백업·임시 복원을
확인한다. 원래 실험 코드는 바꾸지 않는다. 마지막 회차가 끝나면 미리 정한 조건으로
최종 보고서를 생성하고 GitHub에 반영한다. 자료 부족과 효과 불확실도 독립된 결론이며,
자동 모델 승격이나 유리한 결과가 나올 때까지의 연장은 금지한다.
[검증 방향과 종료 기준](docs/validation_direction.md)에 다음 단계와 한계를 정리했다.

### 15. 다음 단계

- [ ] 2~4주 라이브 프로브 실행 및 데이터 수집
- [x] Long 전용 모델 연구 → v3 완성 (compression+reversal, 12h, Ensemble)
- [x] ~~Long 승격 판정: 60+ holdout timestamps 축적 후 재평가~~ → **2026-07-11 WATCH_LONG KILL (§14-bis)**
- [x] LONG production 측정 계약 복구 + 비용 기준 자동 승격 차단 (§14-ter)
- [ ] 새 계약의 독립 12h shadow basket 60개 축적 후 사전등록 기준 재판정
- [ ] app.py 대시보드에 ledger/next_rebalance/refresh_reason 노출
- [ ] Short 모델 재저장 (Ridge feature names 경고 제거)
- [ ] 360일+ 데이터로 추세장 포함 재검증
- [x] ~~프로브 종료 후: 계속/조정/중단 결정~~ → **2026-07-11 시한부 재계약, 판정일 09-01 (§14-bis)**

---

### 16. 외부 연구 전이 검증 — prelude 멀티데이 과확장 (2026-06-25, 기각)

prelude(업비트 KRW 일봉 펌프 레이더)에서 강하게 검증된 신호들을 short-capable 인 xsec_alpha 로
전이할 수 있는지 점검. prelude 는 현물 long-only 라 cross-sectional excess 엣지를 환금 못 했고,
xsec_alpha 는 Bitget 숏이 되므로 후보였다.

- **LVG-XS(저변동 grind-up)**: 이미 `volatility_inv_24h`(proven IC +0.081)로 프로덕션에 존재 → 신규성 0.
- **멀티데이 과확장(rev_1d/3d/7d = -pct_change(24/72/168))**: prelude 가 일봉에서 "이미 며칠 오른
  코인 = 음의 forward = 숏 알파"로 검증한 신호. xsec_alpha 의 reversal 은 1h/4h 단기뿐이라 후보.
  - **단변량 IC(h6, 비침습 측정)**: rev_1d +0.091 / rev_3d +0.067 / rev_7d +0.058 (전부 t>20).
    기존 [rev1h,rev4h,volinv24h] 직교화 후에도 증분 IC rev_1d +0.033(t11.5)·최근30d +0.018(t3.7)
    — **OOS 까지 살아있는 진짜 단변량 신호.**
  - **★병렬 walk-forward holdout 게이트(BASE vs BASE+rev1d,rev3d, XSecRanker, 4 fold)**: 모델
    holdout IC BASE +0.198 → AUG +0.198 (ΔIC mean **−0.0014**, 1/4 fold만 +), 숏 net BASE +0.0038 →
    AUG +0.0038 (Δnet **~0**, 2/4 fold). → **REJECT.**
- **판정:** 멀티데이 과확장은 단변량으론 진짜지만, **XGBoost 랭커가 이미 reversal_4h(corr 0.35)+
  volatility_inv_24h(corr 0.33)의 비선형 상호작용으로 포섭** → 명시 팩터 추가는 모델·net 무개선
  (오히려 용량 희석). **"증분 단변량 IC ≠ 모델 개선"** 의 교과서 사례. data/features.py 변경 없음.
- **메타:** prelude 와 xsec_alpha 가 독립적으로 같은 cross-sectional 팩터 패밀리에 수렴 — 전이할
  free lunch 없음. xsec_alpha 숏이 이미 그 엣지를 수확 중이라는 *확인*. (재현: scratchpad
  xsec_overext_ic_test.py / xsec_overext_wf_gate.py, 프로덕션 무변경 비침습 측정)

---

## 시스템 구조

```
Upbit API ──→ SQLite ──→ 팩터 계산 (크로스섹션 z-score)
                              │
Binance API ─────────────────→│
                              ↓
                 ┌─────────────┴─────────────┐
                 │                           │
          Short 모델 (6h)          Long 모델 (12h)
          unified 10 features      unified 10 features
          absolute next-open       absolute next-open
                 │                           │
          Bitget tradable 필터     Bitget tradable 필터
                 │                           │
       SHORT actionable ≤5       실행·추천 원장 0
          (수동 판단용)          shadow top5 → 엄격 gate
                                            │
                                  WATCH ONLY ≤1 (비실행)
                 │                           │
                 └─────────────┬─────────────┘
                               │
                    CSV + 텔레그램 + 대시보드
                               │
              recommendation ledger + 별도 LONG shadow ledger
```

**스케줄:** systemd timer, 6h 간격
- Short: 매 run 리밸런스
- Long: 11/23 UTC shadow 기록과 조건부 WATCH 심사 (오프사이클 알림 없음)

---

## 2부 — 운영 리얼리티 체크 (2026-04-25)

> 여기부터는 **위 연구가 실제로 돌아간 뒤 드러난 문제들과 그 해결**의 기록이다.
> 위 §1~15는 "연구 → 설계" 단계, 아래는 "운영 → 재설계" 단계.

---

### 16. 원장이 드러낸 진실

2-4주 라이브 프로브가 실제로 돌기 시작한 뒤, **추천-원장(`output/recommendation_ledger.csv`)** 을 감사하면서 세 가지 구조적 문제가 발견됐다.

**16-1. 텔레그램 WATCH_LONG 부호 버그**

`utils/telegram.py::format_performance`가 `side_name == "LONG"` 을 정확 문자열 비교로 처리하고 있어서 `"WATCH_LONG"`은 `else` 분기로 빠져 **SHORT 공식** `(entry−exit)/entry` 으로 계산됐다. 결과: 모든 WATCH LONG 행의 손익 부호가 반대로 표시됨. 원장은 맞게 기록했지만 텔레그램만 거짓말을 하고 있었다.

→ `utils.telegram.realized_return(side, entry, exit)` 단일 헬퍼 도입. `verify_telegram.py` 가 원장↔텔레그램 부호 일관성을 자동 검증 (옛 버그를 regression test로 재현 가능).

**16-2. LONG 82.7% 적중률 = survivorship bias**

처음엔 2σ+ 적중률 82.7%로 보였지만 이는 calibration 윈도우가 학습 데이터와 겹쳐 생긴 인위적 수치였다. 진짜 holdout에서는 **dir_hit 58%, IC 0.13** 수준. bull-regime-only 학습 + 매크로 피처가 "bull-conditional prediction"을 학습해서 bull 구간에서만 과적합한 결과.

**16-3. 90% 방향 불일치 (SHORT vs LONG)**

같은 코인에 대해 SHORT 6h 모델은 91/100 ↓, LONG 12h 모델은 99/100 ↑. 방향 합의 10%. Rank correlation은 +0.55이므로 "**같은 랭킹 순서**를 보고 있지만 **baseline(어디가 0이냐)**이 다름". 원인: SHORT는 전 regime 평균 ≈ 약간 음수, LONG은 bull-only 학습으로 평균 ≈ 양수.

---

### 17. 운영 자동화 인프라

버그가 몇 주간 모른 채 돌았다는 것 자체가 **감시/게이트가 운영에 없었다**는 증거. CLAUDE.md §7의 롤백 규칙은 문서로만 존재했고 자동 집행되지 않았다.

새로 만든 것:

| 파일 | 역할 |
|---|---|
| `scripts/health_snapshot.py` | 세션 킥오프 건강 스냅샷 — 데이터 신선도, IC 상태, 원장 실현 성적, 현재 픽 요약 |
| `utils/preflight.py` | fetch_and_rank 실행 전 게이트 — 데이터 신선도 ≤90min, NaN율 ≤20%, universe churn ≤30% |
| `utils/ic_gate.py` | CLAUDE.md §7 자동 집행 — OK/WARN/FREEZE/LIQUIDATE 상태 머신, 사이드별 추적 |
| `utils/drift_detector.py` | 팩터별 IC 24h vs 7d MA 비교, SIGN_FLIP / 50%+ drop 감지 |
| `utils/enrich.py` | 두 모델 consensus ⚡ + 원장 기반 per-coin 신뢰도 ⭐⚠ |
| `scripts/verify_telegram.py` | 원장↔텔레그램 부호/크기 일관성 regression test |
| `scripts/wf_holdout_harness.py` | 일일 walk-forward holdout IC 측정 + wf_history.json 누적 |

세션 킥오프 의례도 명문화 (CLAUDE.md §0): 모든 편집 전 `python scripts/health_snapshot.py` 먼저.

---

### 18. per-coin 확률 출력 설계

이전 텔레그램은 top-5 basket만 보냈고 "잔차 -0.5%" 같은 숫자가 무슨 의미인지 유저가 알 수 없었다. 전면 재설계:

**σ-bucket calibration (`output/calibration_sigma.json`):**
과거 전체 유니버스 7,600 예측을 스캔해서 `|σ| = |score|/batch_std` 구간별로:
- 방향 적중률 `hit_rate`
- 기대 수익률 `mean_signed_return_pct` (sign(score) × realized_return 평균)
- 평균 절대 수익률 `mean_abs_return_pct`
- 표준편차

**per-coin 출력 필드 (`utils/magnitude.py::predict_one`):**
```
{direction, direction_prob, expected_pct,
 ci_95_low, ci_95_high, sigma, tag (🔥/✅/▫/·),
 coin_vol_pct, position_size_pct}
```

CI는 **코인별 실현 변동성 × 1.96** 으로 계산 → tier가 같아도 코인마다 위험폭이 다름이 시각화됨. Position size는 σ-tier 기반 제안치 (🔥 3% / ✅ 2% / ▫ 1%).

Telegram 한 행:
```
🔥 KAITO ↓  65% 기대-1.29%  변±2.6%  [-6.4, +3.9]  💰 3.0%  ⚡⭐
```
↑ 방향 확률, 기대 %, 코인 자체 변동폭, 95% CI, 제안 사이즈, 두 모델 합의(⚡), 과거 적중 이력(⭐).

---

### 19. 20명 트레이더 토론 — 3 라운드

운영 문제 해결 과정에서 **20명 스페셜리스트(4 배치 × 5명)** 의 병렬 토론을 3회 수행. 우리 프로젝트만의 방식: 각 토론은 실제 코드 + 원장 데이터 접근 권한을 갖고 진행.

**라운드 1: "현재 시스템의 가장 강력한 형태"**
- Batch I 전통 퀀트 / II ML / III 크립토 / IV 실전 트레이더
- 결론: Tier 1 (확률 출력) → Tier 2 (ops) → Tier 3 (피처) → Tier 4 (재학습) 점진 빌드

**라운드 2: "주기·재학습·리셋 정책"**
- 14/20 F1 Unified Regime 선택 (bull 필터 제거)
- 주간 soft retrain + 월간 hard reset + drift 트리거
- Promotion gate: new_IC ≥ old_IC − 0.015 AND ≥ 0.040

**라운드 3: "최종 아키텍처 — 2 모델 유지 vs 통합 vs multi-horizon"**
- 13/20 F1 (피처 파이프라인 통합) — 구현 30분, 리스크 최소
- 5/20 F3 (meta-learner) — 나중에
- 3/20 F2 (multi-horizon single model) — 이 단계에선 과도

---

### 20. F1 통합 아키텍처 (최종 선택)

한 개의 통합 피처 라이브러리로 두 호라이즌을 학습한다.

**`data.features.compute_unified_factors()` — 10개 피처:**
```
reversal_1h, reversal_4h, volatility_inv_24h, order_flow_bear,
range_contraction_12h, binance_lead_1h, kimchi_inv, kimchi_zscore_24h,
dow_bull, hour_vol
```

**두 모델, 같은 입력:**
| 파일 | 호라이즌 | 타겟 | Regime 필터 |
|---|---|---|---|
| `models/xsec_6h.pkl` | 6h | absolute coin_return | 전 regime |
| `models/xsec_12h.pkl` | 12h | absolute coin_return | 전 regime |

**개선 지표:**
| 측정 | 이전 (분리 피처) | F1 (통합) |
|---|---|---|
| 방향 합의 (SHORT↔LONG) | 10-91% | **92%** |
| Rank correlation | +0.55~0.61 | **+0.908** |
| 6h 2σ+ 적중 | 63.7% | **64.6%** |
| 12h 2σ+ 적중 | 64.3% | **70.6%** |
| 6h 2σ+ E[signed] | +1.23% | **+1.29%** |
| 12h 2σ+ E[signed] | +0.37% (bull bias) | **+1.85%** |

Bull regime 필터를 없애고도 12h 성능이 오히려 좋아졌다. 이전의 82.7%는 survivorship bias였음이 확인됨.

---

### 21. 재학습·운영 자동화

**`scripts/retrain_pipeline.py` (주 1회, systemd):**
1. Pre-flight — 데이터 freshness, lock, 디스크
2. 두 모델 후보 학습 (`xsec_6h_candidate.pkl`, `xsec_12h_candidate.pkl`)
3. 홀드아웃 IC 측정 (신/구 모델 양쪽)
4. **Promotion gate:**
   - `new_ic ≥ old_ic − 0.015` AND `new_ic ≥ 0.040`
   - 통과: archive 백업 → 배포 → calibration 재생성
   - 실패: 후보 삭제, 이전 모델 유지, 로그 기록
5. 결과 `output/retrain_history.json` 누적

**Systemd 타이머:**
| 유닛 | 주기 | 역할 |
|---|---|---|
| `xsec-alpha.timer` | 매 6h (05/11/17/23 UTC) | 예측 실행 + 텔레그램 |
| `xsec-telegram-retry.timer` | 1분 | 최신 미전송 텔레그램 재시도 |
| `xsec-experiment-supervisor.timer` (user) | 10분 | 고정 실험 점검·이중 백업·최종 보고 |
| `xsec-measure.timer` | 매일 00:00 UTC | 홀드아웃 IC + drift 체크 |
| `xsec-retrain.timer` | 매주 일 20:00 UTC | F1 retrain_pipeline |
| `xsec-backup.timer` | 매일 18:00 UTC | SQLite hot backup + SSD 최근 3개 이중화 |

시스템 유닛은 `sudo bash deploy/install.sh`와 `sudo bash deploy/install_f1.sh`,
사용자 백업 유닛은 `bash deploy/install_backup.sh`로 배포한다.

부팅 보충 실행은 `alpha → retrain → measure` 순서로 직렬화한다. 데이터
업데이터 잠금이 겹치면 최대 8분간 기다린 뒤 Upbit/Binance 최신 시각과
시장별 신선도를 검증한다. 검증 실패는 임시 실패로 처리하고 배포 정본의
alpha/retrain 유닛은 60초 뒤 재시도하므로, 시장별 커밋 도중의 불완전한
Upbit/Binance 스냅샷으로 추천이나 IC를 계산하지 않는다.
DB 갱신과 두 IC 측정 진입점(`measure_ic.py`, `wf_holdout_harness.py`),
후속 drift detector는 별도의 공유 data-access 잠금을 사용해 설치 유닛의
배포 시점과 무관하게 부분 갱신 스냅샷을 읽지 않는다.

---

### 최종 시스템 다이어그램

```
                    ┌─────────────────────────────┐
                    │  Upbit + Binance 1h OHLCV   │
                    └─────────────┬───────────────┘
                                  ↓
                 ┌────────────────┴────────────────┐
                 │  compute_unified_factors()       │
                 │  10 features × 100 coins × T    │
                 └────────────────┬────────────────┘
                                  ↓ cross-section z-score
                 ┌────────────────┴────────────────┐
                 ↓                                 ↓
        ┌────────────────┐                ┌────────────────┐
        │ xsec_6h.pkl    │                │ xsec_12h.pkl   │
        │ (Ridge+LGBM)   │                │ (Ridge+LGBM)   │
        │ 6h horizon     │                │ 12h horizon    │
        └────────┬───────┘                └────────┬───────┘
                 │          (92% 합의, rc 0.91)     │
                 └─────────────────┬───────────────┘
                                   ↓
                 ┌─────────────────┴──────────────────┐
                 │  σ-bucket calibration              │
                 │  (direction_prob, expected_pct,    │
                 │   ci_95, position_size)            │
                 └─────────────────┬──────────────────┘
                                   ↓
              ┌────────────────────┼────────────────────┐
              ↓                    ↓                    ↓
       ┌──────────┐         ┌──────────┐         ┌──────────┐
       │ enrich   │         │ preflight│         │ ic_gate  │
       │ ⚡⭐⚠ 태그 │         │ NaN/fresh│         │ §7 게이트 │
       └────┬─────┘         └────┬─────┘         └────┬─────┘
            └────────────────────┼────────────────────┘
                                 ↓
                    ┌────────────┴────────────┐
                    │   텔레그램 + CSV 저장    │
                    │  + recommendation_ledger │
                    └─────────────────────────┘

    ⏱ Automation:
    ── 매 6h (예측)        : xsec-alpha.timer
    ── 매일 00:00 UTC (IC) : xsec-measure.timer
    ── 주 1회 일 20:00 UTC : xsec-retrain.timer
                            └→ retrain_pipeline.py (promotion gate)
                                 └→ pass → archive old + deploy new + rebuild calibration
                                 └→ fail → keep old + log
```

---

## 상시 결측 감사와 웹 반영 점검 (2026-11-24)

[감사 계약 및 운영 방법](docs/basket_coverage.md). 336회 파일럿의 판정 기한은 바꾸지 않는다.
별도 타이머가 이후의 관찰도 매일 백업과 대조하며, 실제 공개 웹 요약은 15분마다 확인한다.
선택한 종목의 가격이 있었다는 진단은 공식 무효의 번복이나 실거래 성과가 아니다.

## 운영 정비, 비트겟 기준 성적, BTC 4h 범위 리포트 (2026-12-20)

**질문.** 추천은 실제로 거래하는 거래소에서 어떤 성적을 냈나? 그리고 매 회차 비트코인의 안정 가격대와 롱/숏을 제시할 수 있나?

**발견 1: 감독 서비스가 조용히 죽고 있었다.**
- 10분 주기 감독(파일럿 기록·백업·게시)이 10-24부터 간헐적으로, 12-14부터는 매번 180초 제한에 걸려 강제 종료됐다.
- 원인: 장부를 읽을 때마다 저장된 펀딩·호가 관찰을 전부 다시 계산하는데, 그 안에서 `pd.to_datetime`을 행마다 24만 번 호출했다(158초).
- 부작용: 종료될 때마다 120MB짜리 임시 복원 폴더가 남았다(966개, 94GB).
- 수정 1: 같은 값을 내는 `pd.Timestamp`로 바꾸고, 한 번 해석한 값을 다시 쓰게 했다. 장부 읽기가 158초에서 45초로 줄었다. 운영 장부를 다시 계산해 보니 1,842개 펀딩 기록과 618개 호가 기록이 전부 저장값과 일치했다.
- 수정 2: SIGTERM을 받으면 임시 폴더를 정리하고 끝내게 했다. 백업은 최근 24개, 하루 1개, 보호 체크포인트만 남긴다(50GB → 7GB). 실행 제한은 540초로 늘렸다.

**발견 2: 텔레그램 30일 성적이 실제 거래소 성적과 달랐다.**
- 메시지에 나가던 "30d +0.68%"는 업비트 가격 장부 기준이었다.
- 같은 추천을 비트겟 호가로 재면 결과가 다르다(진입 T+1h, 청산 T+7h, 비용 22bp).
  - 전체 158회: +0.13%/회, t 0.5
  - 최근 30일 60회: **−0.77%/회, t −2.3**, 이긴 회차 33%
- 펀딩을 포함하면 전체 기간이 −0.07%/회, 최근 30일은 −1.07%/회(t −3.2)다. 숏 쪽이 6시간마다 펀딩을 0.2~0.3%p씩 냈다. BTC 헤지를 붙이면 전체 기간도 −0.31%다.
- 30일 평균 IC는 0.043으로, 기준(홀드아웃 0.091 − 0.03 = 0.061)보다 낮았다. 하지만 자동 게이트는 최근 3회만 보기 때문에 계속 OK였다.
- 조치: 메시지와 대시보드 실현 손익 맨 앞 카드가 비트겟 30일 성적(펀딩·헤지 포함)과 IC 30일 경고를 보여 준다. 코인별 기대 수익은 9월 보정값이 실현값과 모순돼 제거했다. 거래 판단은 사용자가 하므로 추천을 차단하지는 않는다.

**발견 3: 공용 가격 DB에 결함이 두 가지 있다.**
- 업비트 05·11·17·23시(UTC) 봉이 반쯤 찬 채로 저장된 뒤 고쳐지지 않는다. KRW-BTC 거래량이 그 시각에만 2~8이고, 다른 시각은 30~280이다.
- `binance_data`에는 고유 키가 없어서 같은 시각의 행(미완성 + 완성)이 중복된다. 로더는 첫 행, 즉 미완성 행을 쓴다.
- 현행 모델은 이 데이터로 학습됐다.
- 사본 복구(`scripts/rebuild_price_db.py`, 69초)
  - 업비트 봉 191,135개를 교체했다. 이 중 177,029개가 기준 시각 봉이었고, 원래 거래량은 완성 봉의 약 12%였다.
  - 바이낸스 중복 행 1,851,067개를 제거했다.
- 재채점(`scripts/rescore_frozen_model.py`, 모델 학습 이후 9-28부터 329회)
  - 지금 방식(판단 시점의 덜 찬 봉 사용)의 IC는 **0.040**이었다.
  - 판단 시점에 닫힌 봉만 쓰면 **0.056**이었다. 진입·청산 구간은 같다. 데이터 수정만으로는 이 값이 바뀌지 않았다. 개선은 학습·운영 불일치를 없앤 데서 온다.
  - 피처와 진입 사이 간격을 없애는 정렬은 0.075~0.10이 나왔다. 미시구조 효과로 보고 근거에서 뺐다.
- 재학습 후보는 최근 12일 홀드아웃에서 현행 모델보다 IC가 약 +0.03 높았다. 46회 표본이라 잡음이 크다.
- **운영 반영 (12-20 08:54~09:18 KST, 사용자 지시 "할 수 있는 수정은 다")**
  - DB 복구: 업비트 191,135봉을 교체했고 바이낸스 중복 1,852,912행을 지웠다. 고유 인덱스를 걸었고 무결성은 ok다.
  - 수집기: 저장된 최근 3시간을 매번 다시 받는다.
  - 판단 봉: `FEATURE_BAR=last_closed`. 측정 계약은 `absolute_open_lag1_anchors_closedbar_v1`이다.
  - IC 게이트: 새 계약의 측정이 3회가 안 되면 직전 계약의 실측으로 이어 붙인다. 현재 동결(FREEZE)도 그대로 이어진다.
  - WF 측정도 같은 판단 봉을 쓴다. DB를 복구하자 기준 시각 봉이 완성 봉이 되면서 진입까지 간격이 0이 됐고, 이 때문에 0.080으로 부풀었다. 닫힌 봉 기준으로 재면 0.036이다.
  - 검증은 v2를 superseded로 닫고 v3(`docs/prereg/coin_short_v3.md`)로 다시 시작한다. 첫 회차는 12-20 05:00Z다.
- **실제 수익 확인 (`scripts/diagnose_feature_bar_pnl.py`)**: 같은 163회를 비트겟 호가와 펀딩으로 재면 지금 방식 +0.00%, 닫힌 봉 +0.07%/회였다(차이 t 0.4).
  - 판단 봉 수정은 정합성 수정이다. 수익 개선의 증거는 아니다.
- **재학습 모델 교체 (12-20 09:41 KST, 사용자 승인)**
  - 닫힌 봉 기준, 후보가 학습하지 않은 최근 46회 비교:
    - 현행 0.040, 후보 0.058, 쌍별 +0.018(t 1.5, 63% 회차 우세). 통계적으로 확정할 수준은 아니다.
  - 교체 근거는 셋이다: 현행 모델은 덜 찬 봉이 섞인 데이터로 학습됐다. 9월 이후 시장 국면이 바뀌었다(BTC −44%). v3에 쌓인 회차가 0이라 교체 비용이 없었다.
  - `retrain_pipeline.py --horizons 6 --min-delta 0`으로 교체했다. 새 6h 모델은 `f71c2e04…`이고, 12h는 그대로다.
    - 첫 시도는 막혔다. 12h 보정에 하락장 표본이 없어서 반영 검증에서 실패했다. 바뀌지 않는 모델의 보정은 운영 값을 넘기도록 고친 뒤 반영했다.
- **검증 설계 변경:** v3을 '고정 모델'이 아니라 '주간 재학습 절차' 검증으로 바꿨다(개정 1, 첫 회차 전). 모델 하나를 150일 고정하면 낡기 때문이다.
- **부작용과 위험**
  - 반영 작업이 `data_access` 잠금을 잡고 있는 동안 09:00 측정이 480초를 기다리다 실패했다(exit 75). 수동으로 다시 돌렸고, 이후 반영 가드에 00:00 UTC 시간대를 추가했다.
  - 다른 작업 때문에 스왑이 가득 차서, systemd-oomd가 감독 유닛을 두 번 강제 종료했다(08:24, 09:02).
  - 상위 gan_t의 수동 스크립트 `collect_all_data.py`는 고유 키와 충돌할 수 있다(append).
  - **12-20 14:00 실행 실패 (제 실수).** 새 `upsert_candles`가 업비트 응답의 자체 `timestamp` 칸 때문에 열이 하나 많은 행을 받아 실패했다. 테스트용 가짜 응답에는 이 칸이 없었다.
    - 05:00Z 회차는 추천 없이 누락됐다. 그 회차의 SHORT는 IC 동결 상태라, 실행됐더라도 관찰 전용이었다.
    - 15:00에 고쳤고(b562aea), 수집을 수동으로 한 번 끝까지 돌려 확인했다. 테스트도 실제 응답 형태로 바꿨다.

**BTC 4h 범위 리포트** ([운영 문서](docs/btc_report.md), [사전등록](docs/prereg/btc_range_v1.md))
- 홀드아웃을 열기 전에 기준을 커밋하고 공개했다. 홀드아웃(2025-07 ~ 2026-12)은 한 번만 열었다.
- 범위
  - R2(HAR-FHS)는 커버리지 50.0%/79.8%로 잘 맞았다.
  - 하지만 기준선(B0) 대비 개선이 4.1%로, 사전에 정한 5%에 못 미쳤다.
  - 그래서 B0+ACI로 내보내고, R2는 라이브 도전자로 둔다.
- 롱/숏
  - "구간 바닥 롱 / 천장 숏" 규칙은 손실이다. 롱 −0.22%/회(t −3.7), 숏 −0.26%/회(t −3.7)이고, 비용 전에도 음수다.
  - **그래서 방향 제안은 내지 않는다.**
- 매물대는 현재가 중심 구간보다 가격이 머무는 비율이 32%p 낮았다. 사용하지 않는다.
- 자가 피드백
  - 매 회차 채점하고 ACI로 보정한다.
  - 도전자가 기준을 넘으면 **교체를 제안**한다. 교체는 사용자가 승인해야 한다.
  - 시도 횟수는 모두 기록한다.

**한계.**
- 메시지를 받자마자(5분 뒤) 진입해도 회당 +0.21%로, 1시간 뒤 진입(+0.25%)과 같았다(`scripts/diagnose_entry_timing.py`). 차이는 진입 시점에서 온 것이 아니다. 봉 시가 대신 실제 호가로 재면 회당 약 13bp가 더 빠진다. 업비트 장부(99회)와 비트겟(60회)은 집계 정의가 달라, 나머지 차이가 순수한 거래소 효과인지는 판단을 보류한다.
- 펀딩은 연구 DB가 커버하는 창에만 포함된다.
- BTC 범위의 커버리지 보장은 과거 기준이다. 라이브 첫 검토는 2027-01-20이다.

## 라이선스

개인 연구용. 투자 조언이 아님.
