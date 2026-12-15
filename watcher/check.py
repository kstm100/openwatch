"""깃허브 Actions가 10분마다 실행하는 감시 한 회차.

1) targets.json의 감시 대상마다 LSTM 예측 점수와 예매 지평으로 이번 회차에 확인할지 정한다.
2) 확인할 대상은 롯데시네마 예매 페이지의 시간표 패널을 캡처하고, HTML(시간표 버튼 유무)과
   CNN 5개 앙상블로 오픈 전·오픈·오류를 판정한다.
3) 결과를 docs/data/status.json과 docs/data/shots/<id>.png에 저장한다 → 깃허브 페이지가 보여 준다.
4) 처음 오픈을 확인하면 (설정된 경우) 디스코드로 알린다.
"""
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nets import CNN, LSTM  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ROOT / "targets.json"
DATA = ROOT / "docs" / "data"
SHOTS = DATA / "shots"
STATUS = DATA / "status.json"
KST = timezone(timedelta(hours=9))
OPEN_CONF = 0.80
HISTORY_MAX = 300


def now_kst():
    return datetime.now(KST).replace(tzinfo=None)


def interval_min(p, dleft):
    """예측 점수가 높거나 상영일까지 8일 이내(예매 지평)면 매 회차(10분), 그 밖에는 더 드물게."""
    if p >= 0.7 or 0 <= dleft <= 8:
        return 10
    if p >= 0.4:
        return 20
    return 60


def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def notify(text):
    url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        return
    try:
        requests.post(url, json={"content": text}, timeout=10)
    except requests.RequestException:
        pass


def main(force=False):
    SHOTS.mkdir(parents=True, exist_ok=True)
    targets = load_json(TARGETS, [])
    status = load_json(STATUS, {"targets": {}, "runs": []})
    now = now_kst()
    lstm, cnn, driver = LSTM(), None, None
    run = {"t": now.isoformat(timespec="seconds"), "checked": [], "skipped": [], "errors": []}
    run_url = os.getenv("RUN_URL", "")
    if run_url:
        run["url"] = run_url

    for tg in targets:
        tid = tg["id"]
        st = status["targets"].setdefault(tid, {"history": []})
        st.update({k: tg.get(k) for k in ("movie", "theater", "region", "date", "special", "release_date", "added", "via")})
        show = datetime.fromisoformat(tg["date"])
        release = datetime.fromisoformat(tg.get("release_date") or tg["date"])
        dleft = (show.date() - now.date()).days
        p = lstm.score(now.replace(minute=0, second=0, microsecond=0), release)
        st.update({"p": round(p, 4), "dleft": dleft, "interval_min": interval_min(p, dleft)})

        if dleft < 0:
            st["state"] = "ended"; run["skipped"].append(tid); continue
        if st.get("state") == "open" and not force:
            run["skipped"].append(tid); continue
        last = st.get("last_checked")
        if last and not force and now - datetime.fromisoformat(last) < timedelta(minutes=st["interval_min"] - 2):
            run["skipped"].append(tid); continue

        shot = SHOTS / f"{tid}.png"
        rec = {"t": now.isoformat(timespec="seconds"), "p": round(p, 3)}
        try:
            from lotte import DateNotListed, check, make_driver
            if driver is None:
                driver = make_driver()
            t0 = time.time()
            try:
                dom = check(driver, tg, shot)
                cnn = cnn or CNN()
                probs = cnn.predict(shot)
                rec.update({"dom": dom, "cnn": [round(v, 3) for v in probs]})
                if dom == 1 or probs[1] >= OPEN_CONF:
                    state = "open"
                elif dom == 0 or probs[0] >= max(probs):
                    state = "before"
                else:
                    state = "error"
                rec["note"] = "HTML과 CNN 판정이 다름" if (dom is not None and (dom == 1) != (probs[1] >= OPEN_CONF)) else ""
            except DateNotListed as e:
                state, rec["note"] = "before", str(e)
            except RuntimeError as e:
                if "스페셜관' 탭이 없음" in str(e):
                    state, rec["note"] = "before", "그 날짜에 스페셜관 상영이 아직 없음"
                else:
                    raise
            rec["state"] = state
            rec["sec"] = round(time.time() - t0, 1)
            if state == "open" and st.get("state") != "open":
                st["opened_at"] = rec["t"]
                notify(f"[오픈워치] {tg.get('movie') or ''} {tg['theater']} {'스페셜관 ' if tg.get('special') else ''}{tg['date']} 예매가 열렸습니다. "
                       f"https://www.lottecinema.co.kr/NLCHS/Ticketing")
            st["state"] = state
            st["shot"] = f"data/shots/{tid}.png" if shot.exists() else None
            run["checked"].append(tid)
        except Exception as e:  # 접속 차단·페이지 구조 변경 등
            rec.update({"state": "fail", "note": f"{type(e).__name__}: {str(e)[:200]}"})
            st["state"] = st.get("state") if st.get("state") in ("open", "before") else "fail"
            run["errors"].append({"id": tid, "msg": rec["note"]})
            traceback.print_exc()
        st["last_checked"] = rec["t"]
        st["last"] = rec
        st["history"] = (st["history"] + [rec])[-HISTORY_MAX:]
        print(tid, rec)

    if driver is not None:
        driver.quit()
    # 대상에서 빠진 항목 정리
    ids = {t["id"] for t in targets}
    status["targets"] = {k: v for k, v in status["targets"].items() if k in ids}
    status["order"] = [t["id"] for t in targets]
    if not run["checked"] and not run["errors"]:
        # 확인한 대상이 없으면 10분에 한 번만 '살아 있음' 시각을 남긴다 (커밋 수를 줄이려고)
        last = status.get("updated")
        if last and now - datetime.fromisoformat(last) < timedelta(minutes=10) and status.get("_ids") == status["order"]:
            return
    else:
        status["runs"] = (status.get("runs", []) + [run])[-200:]
    status["_ids"] = status["order"]
    status["updated"] = now.isoformat(timespec="seconds")
    STATUS.write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def save_results(msg):
    git("add", "docs/data")
    if git("diff", "--cached", "--quiet").returncode == 0:
        return
    git("commit", "-q", "-m", msg)
    for _ in range(4):
        if git("pull", "-q", "--rebase", "-X", "theirs").returncode == 0 and git("push", "-q").returncode == 0:
            return
        time.sleep(5)


def loop(minutes, tick=120):
    """minutes 동안 tick초마다 깨어나 확인할 차례가 된 대상만 확인하고 결과를 바로 올린다.
    새로 등록된 대상은 확인 기록이 없으므로 다음 tick(최대 2분)에 바로 확인된다."""
    end = time.time() + minutes * 60
    first = True
    while time.time() < end - tick:
        git("pull", "-q", "--rebase", "-X", "theirs")
        main(force=first and os.getenv("FORCE") == "1")
        first = False
        save_results(f"감시 결과 {now_kst():%m/%d %H:%M}")
        time.sleep(tick)


if __name__ == "__main__":
    if "--loop" in sys.argv:
        loop(int(sys.argv[sys.argv.index("--loop") + 1]))
    else:
        main(force="--force" in sys.argv or os.getenv("FORCE") == "1")
