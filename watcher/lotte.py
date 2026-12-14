"""롯데시네마 예매 페이지에서 극장 → 날짜 → (스페셜관 탭)을 고르고 시간표 패널만 캡처한다.
robots.txt에서 금지하지 않은 예매 페이지만 열고, 클릭 사이에 2.5초씩 쉬어 서버 부하를 줄인다."""
import time

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By

URL = "https://www.lottecinema.co.kr/NLCHS/Ticketing"
CLICK_WAIT = 2.5


class DateNotListed(Exception):
    """달력에 그 날짜가 아직 없음 = 그 날짜 예매가 아직 열리지 않음."""


def make_driver():
    o = Options()
    o.add_argument("--headless=new")
    o.add_argument("--window-size=1280,1600")
    o.add_argument("--lang=ko-KR")
    o.add_argument("--no-sandbox")
    o.add_argument("--disable-dev-shm-usage")
    o.add_argument("--disable-gpu")
    d = webdriver.Chrome(options=o)
    d.set_page_load_timeout(60)
    return d


class Lotte:
    def __init__(self, driver):
        self.d = driver

    def _vis(self, xpath, root=None):
        return [e for e in (root or self.d).find_elements(By.XPATH, xpath) if e.is_displayed()]

    def _click(self, el):
        self.d.execute_script("arguments[0].click()", el)
        time.sleep(CLICK_WAIT)

    @property
    def panel(self):
        return self.d.find_element(By.CSS_SELECTOR, "div.article_time")

    def _panel_date(self):
        return self.panel.text.split("(")[0].strip()

    def open(self, theater, region="서울"):
        self.d.get(URL)
        time.sleep(6)
        reg = self._vis(f"//a[starts-with(normalize-space(.), '{region}')]")
        if reg:
            self._click(reg[0])
        links = self._vis(f"//a[normalize-space(text())='{theater}']")
        if not links:
            raise RuntimeError(f"극장 '{theater}'을(를) 찾지 못함 (페이지가 바뀌었거나 접속이 막힘)")
        self._click(links[0])

    def select_date(self, date, max_pages=6):
        day = str(int(date[-2:]))
        for _ in range(max_pages):
            for lb in self._vis(f".//label[strong[normalize-space(text())='{day}']]", self.panel):
                self._click(lb)
                if self._panel_date() == date:
                    return True
            nxt = self._vis(".//button[contains(@class,'owl-next')]", self.panel)
            if not nxt or "disabled" in (nxt[0].get_attribute("class") or ""):
                break
            self._click(nxt[0])
        return False

    def select_tab(self, name):
        xpath = f".//button[contains(@class,'tab_tit')][normalize-space(.)='{name}']"
        tabs = self._vis(xpath, self.panel)
        if not tabs:
            raise RuntimeError(f"'{name}' 탭이 없음")
        self._click(tabs[0])
        tab = self._vis(xpath, self.panel)
        if not tab or "active" not in (tab[0].find_element(By.XPATH, "..").get_attribute("class") or "").split():
            raise RuntimeError(f"'{name}' 탭이 활성화되지 않음")

    def dom_state(self):
        """시간표 버튼이 있으면 1(오픈), '준비하고 있습니다'면 0(오픈 전), 그 밖에는 None."""
        if self._vis(".//button[contains(@class,'schedule_box')]", self.panel):
            return 1
        if "준비하고 있습니다" in self.panel.text:
            return 0
        return None


def check(driver, target, shot_path):
    """대상 하나를 확인해 시간표 패널을 shot_path에 저장하고 DOM 상태를 돌려준다."""
    lt = Lotte(driver)
    lt.open(target["theater"], target.get("region", "서울"))
    if not lt.select_date(target["date"]):
        driver.save_screenshot(str(shot_path))
        raise DateNotListed(f"{target['date']}이(가) 아직 예매 달력에 없음")
    if target.get("special"):
        lt.select_tab("스페셜관")
    lt.panel.screenshot(str(shot_path))
    return lt.dom_state()
