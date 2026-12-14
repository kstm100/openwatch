# 오픈워치 (OpenWatch)

롯데시네마 특별관 예매가 열렸는지 **깃허브 Actions가 약 10분마다 실제로 확인**하고, 결과를 깃허브 페이지로 보여 주는 웹앱입니다.

- 확인: 예매 페이지에서 극장 → 날짜 → 스페셜관 탭을 고르고 시간표 패널만 캡처 (Selenium, 헤드리스 크롬)
- 판정: 시간표 버튼 유무(HTML) + 소형 CNN 5개 앙상블 (오픈 확률 0.8 이상일 때만 오픈)
- 확인 주기: LSTM 예측 점수와 예매 지평(상영 8일 이내)으로 10·20·60분 중 선택
- 웹페이지: 실시간 감시 결과, 관심 상영 예측(LSTM, 브라우저 안에서 계산), 캡처 판정(CNN), 표본화 시뮬레이터, 논문

## 감시 대상 바꾸기
`targets.json`을 고칩니다. 극장 이름은 롯데시네마 예매 페이지에 나오는 이름 그대로 씁니다.

```json
{"id": "wt-1224-sp", "movie": "", "theater": "월드타워", "region": "서울", "date": "2026-12-24", "special": true, "release_date": ""}
```

## 처음 한 번 설정
1. Settings → Pages → Source: **Deploy from a branch**, Branch: `main` / `/docs` → Save
2. (선택) Settings → Secrets and variables → Actions → `DISCORD_WEBHOOK_URL`을 넣으면 오픈 시 디스코드 알림
3. Actions 탭에서 `watch` → **Run workflow**로 바로 한 번 실행 가능

## 구조
- `watcher/check.py` 감시 한 회차 · `watcher/lotte.py` 예매 페이지 조작 · `watcher/nets.py` LSTM·CNN (numpy, 텐서플로 없이)
- `docs/` 깃허브 페이지 (`docs/models/*.bin` 가중치는 웹과 감시가 같이 씀) · `docs/data/` 감시 결과(자동 커밋)
- `.github/workflows/watch.yml` 10분마다 실행

## 한계
- 깃허브 예약 실행은 늦어지거나 건너뛰어질 수 있어 30초 단위 감시는 하지 않습니다.
- LSTM은 실제 오픈 기록이 아닌 가정으로 만든 기록 300건으로 학습했습니다. CNN은 롯데시네마 4개 극장 화면으로 학습했습니다.
- robots.txt에서 금지하지 않은 예매 페이지만 열고, 클릭 사이에 2.5초씩 쉽니다.
