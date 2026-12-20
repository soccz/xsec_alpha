# AGENTS.md — xsec_alpha 운영 규칙 (2026-10-04)

Codex, Claude 등 이 저장소를 수정하는 모든 에이전트에 적용한다. 상세 규칙은 `CLAUDE.md`, 결정 기록은 `/home/soccz/22tb/DECISIONS.md` §8에 있다.

## 1. 작업 트리가 곧 운영이다
- systemd 서비스(alpha·measure·retrain·telegram-retry, user: experiment-supervisor·backup·btc-report·venue-performance 등)는 이 디렉터리 코드를 그대로 실행한다. **파일을 저장하는 순간 배포된다.** 운영 경로 코드는 git worktree(`$TMPDIR` 아래)에서 고치고 테스트한 뒤, 실행 사이에 fast-forward로 반영한다.
- 감독 유닛(2026-12-20): 제한 540초(drop-in `timeout.conf`). SIGTERM을 받으면 `SupervisorTerminated`를 던지고 임시 폴더·잠금을 정리한 뒤 끝난다. 장부를 읽을 때 저장된 관찰을 전부 다시 계산하므로, 그 경로에서는 행마다 `pd.to_datetime`을 호출하지 않는다.
- `btc/` 패키지(BTC 4h 리포트)와 `scripts/coin_venue_performance.py`는 alpha·파일럿의 import 체인 밖에 있다. 그 둘을 거기에 import하지 않는다.
- **판단 봉 (2026-12-20 컷오버)**
  - `config.Data.FEATURE_BAR=last_closed`: 기준 시각 t의 신호는 t−1h 닫힌 봉의 피처로 점수를 낸다. 진입·수익 구간은 그대로다.
  - IC 계약은 `absolute_open_lag1_anchors_closedbar_v1`이다. `ic_gate`는 이 계약의 측정이 3회 미만이면 직전 v1 실측으로 창을 채운다.
  - **복구된 DB에서 기준 시각 봉으로 점수를 내면 진입까지 간격이 0이 된다. 그러면 미시구조 효과로 값이 부푼다.** 새 측정 코드도 `FEATURE_BAR`를 따라야 한다.
- **운영 DB 쓰기 작업** (예: `scripts/cutover_price_data.py`)
  - 신호 시각 ±30분, 00:00 UTC 측정(23:45~00:20)을 피한다.
  - 쓰기 전에 두 DB를 순차로 읽어 캐시를 데운다. 캐시가 차가우면 무작위 IO가 HDD를 막는다.
- 운영 코드를 바꾸기 전에 다음을 확인한다:
  - import 스모크: `python -c 'import scripts.fetch_and_rank, scripts.supervise_experiment, utils.dashboard_publish, utils.forecast_audit, utils.rotation_pilot'`
  - 관련 pytest
- 배포 시각:
  - 신호 런(KST 02/08/14/20시) 직후 +50분 무렵에 한다.
  - 감독 틱(매 10분 :X1:30 UTC — 2026-10-05에 정시+90초로 이동, 펀딩 정산 ±60초 경계 회피)과 겹치지 않게 한다.

## 2. 336회 국면 전환 파일럿 보호 (등록 2026-09-30, 종료 약 2026-12-24, hard review 2026-12-25 21:00 KST)
- 동결 소스 6개는 수정 금지이며 쓰기 권한도 제거돼 있다: `utils/rotation_pilot.py`, `utils/rotation_research.py`, `utils/prospective.py`, `utils/regime_observer.py`, `utils/eval_metrics.py`, `scripts/rotation_pilot.py`.
- 패키지 버전이 고정돼 있다: numpy 1.26.4, pandas 2.1.4, scipy 1.11.4(`~/.local`). `pip install --user`·`pip uninstall`을 금지한다.
- 숨은 결합: `scripts/supervise_experiment.py`가 `scripts.fetch_and_rank`를 try 없이 import한다. 따라서 fetch_and_rank, config, utils.bitget, utils.logger, utils.run_lock, utils.model_release 중 하나라도 import가 깨지면 alpha와 파일럿 캡처가 함께 멈춘다.

## 3. 모델 교체 규칙 (2026-10-04 동결 → 2026-12-20 등록 절차로 변경)
- **허용되는 자동 교체:** 등록된 절차에 따른 6h 교체만 자동으로 허용한다. 사용자 승인("이대로 가자")을 받았다.
  - 절차 정의: `docs/prereg/coin_short_v3.md` 개정 1
  - 실행: `xsec-retrain-weekly.timer`(일 20:40 UTC)가 `scripts/weekly_retrain.py`를 실행하고, 이 스크립트가 `retrain_pipeline.py --horizons 6 --min-delta 0`을 실행한다.
  - 교체 결과는 텔레그램으로 알린다.
- **여전히 사용자 결정이 필요한 것:** 12h 교체, `--force`, 일정 밖 수동 교체, 절차 자체의 변경. 이것들은 v3 검증을 무효로 만든다.
- **시스템 재학습:** 시스템 유닛 `xsec-retrain`은 `--dry-run` drop-in을 유지한다. 측정만 하고 DB를 갱신한다.
- **새 모델 연구:** 운영 모델을 덮어쓰지 않는다. 섀도 후보로 추가하고 `docs/prereg/` 사전등록을 따른다.
- **반영 검증:** 바뀌지 않는 모델의 보정(calibration)이 새로 만들 때 비면, 운영 보정을 그대로 넘긴다(`_provenance.carried_forward`). 바뀌는 모델의 보정이 비면 반영을 중단한다.

## 4. 사전등록 존중
- README §14-bis 블록(450~476행)은 수정하지 않는다.
- 판정·편차·개정은 블록 밖 별도 절과 DECISIONS.md에 기록한다. 결과를 본 뒤 기준을 바꾸지 않는다.
- **기한과 기본값은 반드시 `docs/deadlines.json`에 등록한다.** 문장으로만 적지 않는다. `scripts/check_deadlines.py`가 매일 09:25 KST(`xsec-deadlines.timer`)에 점검한다. 7일·1일 전에 알림을 보내고, 기한이 지나면 기본값을 기록하고 텔레그램으로 알린다. §14-bis 데드맨이 문장으로만 있어서 판정이 33일 늦어진 일이 있었고, 그 재발을 막기 위한 규칙이다.

## 5. 부하·임시 파일·비밀
- 호스트는 부하에 민감하다(바쁜 HDD, inotify 여유 거의 없음). 무거운 분석은 백업 스냅샷(`/home/soccz/22tb/backups/xsec_db/`)에서 `nice -n 19 ionice -c3`로 돌리고, 병렬 작업은 최소화한다.
- 루트 `/tmp`를 쓰지 않는다. `$TMPDIR`(`/home/soccz/22tb/tmp`) 또는 `output/` 아래를 쓴다.
- `.env`, 텔레그램 토큰, sudo 비밀번호를 명령줄·로그·대화에 쓰지 않는다.
