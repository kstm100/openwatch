"""웹페이지의 '실시간 감시 등록'이 만든 깃허브 이슈를 읽어 targets.json 맨 앞에 감시 대상을 넣는다.

이슈 제목은 '[감시 등록]'으로 시작하고, 본문에 ```json {...} ``` 블록이 있어야 한다.
결과 문장을 GITHUB_OUTPUT의 message에 쓰고, 성공하면 ok=1.
"""
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ROOT / "targets.json"
KST = timezone(timedelta(hours=9))
THEATERS = {"월드타워": "서울", "건대입구": "서울", "용산": "서울", "김포공항": "서울", "노원": "서울", "가산디지털": "서울"}
MAX_ACTIVE = 12


def out(ok, msg):
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"ok={1 if ok else 0}\n")
            f.write("message<<EOF\n" + msg + "\nEOF\n")
    print(ok, msg)
    sys.exit(0)


def main():
    body = os.getenv("ISSUE_BODY", "")
    m = re.search(r"```json\s*(\{.*?\})\s*```", body, re.S)
    if not m:
        out(False, "등록 정보(json)를 찾지 못했습니다. 오픈워치 페이지의 '실시간 감시 등록' 버튼으로 다시 만들어 주세요.")
    try:
        req = json.loads(m.group(1))
    except ValueError:
        out(False, "등록 정보(json)를 읽지 못했습니다.")

    theater = str(req.get("theater", "")).strip()
    date = str(req.get("date", "")).strip()
    movie = str(req.get("movie", "")).strip()[:40]
    release = str(req.get("release_date", "")).strip()
    special = bool(req.get("special", True))
    if theater not in THEATERS:
        out(False, f"지원하는 극장이 아닙니다: {theater or '(빈칸)'} — 가능: {', '.join(THEATERS)}")
    try:
        d = datetime.strptime(date, "%Y-%m-%d").date()
    except ValueError:
        out(False, f"상영일 형식이 올바르지 않습니다: {date or '(빈칸)'}")
    today = datetime.now(KST).date()
    if d < today:
        out(False, f"상영일 {date}은(는) 이미 지났습니다.")
    if d > today + timedelta(days=40):
        out(False, f"상영일은 오늘부터 40일 안이어야 합니다: {date}")
    if release:
        try:
            datetime.strptime(release, "%Y-%m-%d")
        except ValueError:
            release = ""

    targets = json.loads(TARGETS.read_text(encoding="utf-8"))
    for t in targets:
        if t["theater"] == theater and t["date"] == date and bool(t.get("special")) == special:
            out(False, f"이미 감시 중입니다: {theater} {'스페셜관' if special else '전체'} {date} (id {t['id']})")
    try:  # 이미 오픈이 확인된 대상은 더 확인하지 않으므로 세지 않는다
        states = json.loads((ROOT / "docs/data/status.json").read_text(encoding="utf-8")).get("targets", {})
    except (OSError, ValueError):
        states = {}
    active = [t for t in targets if t["date"] >= today.isoformat() and states.get(t["id"], {}).get("state") != "open"]
    if len(active) >= MAX_ACTIVE:
        out(False, f"감시 대상이 이미 {MAX_ACTIVE}개라 더 넣을 수 없습니다(한 회차가 너무 길어지는 것을 막기 위해).")

    tid = re.sub(r"[^a-z0-9-]", "", str(req.get("id", "")).lower())[:40] or f"u-{date[5:7]}{date[8:]}-{int(datetime.now().timestamp()) % 100000}"
    if any(t["id"] == tid for t in targets):
        tid = f"{tid}-{int(datetime.now().timestamp()) % 1000}"
    entry = {"id": tid, "movie": movie, "theater": theater, "region": THEATERS[theater], "date": date,
             "special": special, "release_date": release,
             "added": datetime.now(KST).replace(tzinfo=None).isoformat(timespec="seconds"),
             "via": f"issue #{os.getenv('ISSUE_NUMBER', '?')}"}
    targets.insert(0, entry)  # 새로 등록한 대상을 맨 앞에
    TARGETS.write_text("[\n" + ",\n".join("  " + json.dumps(t, ensure_ascii=False) for t in targets) + "\n]\n", encoding="utf-8")
    out(True, f"등록했습니다: {movie + ' · ' if movie else ''}{theater} {'스페셜관' if special else '전체'} {date} (id `{tid}`). "
              f"감시가 돌고 있으면 2분 안에, 아니면 다음 실행에서 첫 확인을 합니다. 결과: https://kstm100.github.io/openwatch/")


if __name__ == "__main__":
    main()
