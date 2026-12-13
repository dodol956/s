"""yfinance로 시세를 받아 기술적 지표 + 분위수 ML 예측을 합친 점수를 계산하고 docs/data/stocks.json 에 저장."""
import json, sys, time, warnings
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor


warnings.filterwarnings("ignore")
# 분석 대상 종목 (yfinance 티커: 코스피 .KS, 코스닥 .KQ). 여기만 고치면 종목을 바꿀 수 있어요.
UNIVERSE = {
    "KR": {
        "005930.KS": "삼성전자",
        "000660.KS": "SK하이닉스",
        "373220.KS": "LG에너지솔루션",
        "207940.KS": "삼성바이오로직스",
        "005380.KS": "현대차",
        "000270.KS": "기아",
        "035420.KS": "NAVER",
        "035720.KS": "카카오",
        "051910.KS": "LG화학",
        "006400.KS": "삼성SDI",
        "068270.KS": "셀트리온",
        "105560.KS": "KB금융",
        "055550.KS": "신한지주",
        "012330.KS": "현대모비스",
        "066570.KS": "LG전자",
        "009150.KS": "삼성전기",
        "086790.KS": "하나금융지주",
        "316140.KS": "우리금융지주",
        "032830.KS": "삼성생명",
        "000810.KS": "삼성화재",
        "028260.KS": "삼성물산",
        "003550.KS": "LG",
        "034730.KS": "SK",
        "096770.KS": "SK이노베이션",
        "017670.KS": "SK텔레콤",
        "030200.KS": "KT",
        "015760.KS": "한국전력",
        "033780.KS": "KT&G",
        "090430.KS": "아모레퍼시픽",
        "011200.KS": "HMM",
        "010130.KS": "고려아연",
        "005490.KS": "POSCO홀딩스",
        "003670.KS": "포스코퓨처엠",
        "009540.KS": "HD한국조선해양",
        "329180.KS": "HD현대중공업",
        "042660.KS": "한화오션",
        "012450.KS": "한화에어로스페이스",
        "064350.KS": "현대로템",
        "267260.KS": "HD현대일렉트릭",
        "034020.KS": "두산에너빌리티",
        "010140.KS": "삼성중공업",
        "018260.KS": "삼성에스디에스",
        "011070.KS": "LG이노텍",
        "259960.KS": "크래프톤",
        "036570.KS": "엔씨소프트",
        "251270.KS": "넷마블",
        "352820.KS": "하이브",
        "128940.KS": "한미약품",
        "000100.KS": "유한양행",
        "097950.KS": "CJ제일제당",
        "004020.KS": "현대제철",
        "024110.KS": "기업은행",
        "138040.KS": "메리츠금융지주",
        "010950.KS": "S-Oil",
        "161390.KS": "한국타이어앤테크놀로지",
        "011170.KS": "롯데케미칼",
        "326030.KS": "SK바이오팜",
        "247540.KQ": "에코프로비엠",
        "086520.KQ": "에코프로",
        "196170.KQ": "알테오젠",
        "028300.KQ": "HLB",
        "263750.KQ": "펄어비스",
        "058470.KQ": "리노공업",
        "214150.KQ": "클래시스",
        "145020.KQ": "휴젤",
    },
    "US": {
        "AAPL": "Apple",
        "MSFT": "Microsoft",
        "NVDA": "NVIDIA",
        "GOOGL": "Alphabet",
        "AMZN": "Amazon",
        "META": "Meta",
        "TSLA": "Tesla",
        "AVGO": "Broadcom",
        "AMD": "AMD",
        "NFLX": "Netflix",
        "JPM": "JPMorgan",
        "V": "Visa",
        "LLY": "Eli Lilly",
        "COST": "Costco",
        "ORCL": "Oracle",
        "PLTR": "Palantir",
        "BRK-B": "Berkshire Hathaway",
        "UNH": "UnitedHealth",
        "XOM": "Exxon Mobil",
        "MA": "Mastercard",
        "HD": "Home Depot",
        "PG": "Procter & Gamble",
        "JNJ": "Johnson & Johnson",
        "ABBV": "AbbVie",
        "MRK": "Merck",
        "WMT": "Walmart",
        "BAC": "Bank of America",
        "CVX": "Chevron",
        "KO": "Coca-Cola",
        "PEP": "PepsiCo",
        "CRM": "Salesforce",
        "ADBE": "Adobe",
        "CSCO": "Cisco",
        "ACN": "Accenture",
        "MCD": "McDonald's",
        "TMO": "Thermo Fisher",
        "ABT": "Abbott",
        "INTC": "Intel",
        "QCOM": "Qualcomm",
        "TXN": "Texas Instruments",
        "AMAT": "Applied Materials",
        "MU": "Micron",
        "LRCX": "Lam Research",
        "IBM": "IBM",
        "NOW": "ServiceNow",
        "INTU": "Intuit",
        "DIS": "Disney",
        "NKE": "Nike",
        "SBUX": "Starbucks",
        "BA": "Boeing",
        "CAT": "Caterpillar",
        "GE": "GE Aerospace",
        "GS": "Goldman Sachs",
        "MS": "Morgan Stanley",
        "WFC": "Wells Fargo",
        "AMGN": "Amgen",
        "PFE": "Pfizer",
        "TMUS": "T-Mobile",
        "UBER": "Uber",
        "COIN": "Coinbase",
        "PYPL": "PayPal",
        "T": "AT&T",
        "VZ": "Verizon",
        "LOW": "Lowe's",
        "TGT": "Target",
        "ARM": "Arm Holdings",
        "ASML": "ASML",
        "TSM": "TSMC",
    },
}

HORIZON = 20  # 예측 기간: 20거래일(약 1개월)
FEATS = ["r5", "r20", "r60", "rsi", "macd", "vol20", "d20", "d60", "d120"]
OUT = Path(__file__).resolve().parent / "_site" / "data" / "stocks.json"


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def features(c):
    f = pd.DataFrame(index=c.index)
    f["r5"], f["r20"], f["r60"] = c.pct_change(5), c.pct_change(20), c.pct_change(60)
    f["rsi"] = rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    f["vol20"] = c.pct_change().rolling(20).std()
    for n in (20, 60, 120):
        f[f"d{n}"] = c / c.rolling(n).mean() - 1
    return f


def tech_score(row, c):
    s, sig = 50, []
    ma20, ma60 = c.rolling(20).mean().iloc[-1], c.rolling(60).mean().iloc[-1]
    checks = [
        (c.iloc[-1] > ma20, 6, "주가가 20일선 위", "주가가 20일선 아래"),
        (ma20 > ma60, 8, "20일선이 60일선 위 (상승 추세)", "20일선이 60일선 아래 (하락 추세)"),
        (row.d120 > 0, 6, "주가가 120일선 위", "주가가 120일선 아래"),
        (row.macd > 0, 8, "MACD가 시그널선 위 (상승 신호)", "MACD가 시그널선 아래 (하락 신호)"),
    ]
    for ok, pts, yes, no in checks:
        s += pts if ok else -pts
        sig.append(yes if ok else no)
    if row.rsi < 30:
        s += 8; sig.append(f"RSI {row.rsi:.0f} 과매도 (반등 가능)")
    elif row.rsi > 75:
        s -= 10; sig.append(f"RSI {row.rsi:.0f} 과매수 (조정 가능)")
    elif row.rsi >= 50:
        s += 4; sig.append(f"RSI {row.rsi:.0f} (매수세 우위)")
    else:
        s -= 4; sig.append(f"RSI {row.rsi:.0f} (매도세 우위)")
    if row.r60 > 0.10:
        s += 6; sig.append(f"60일 수익률 {row.r60*100:+.0f}% (강한 모멘텀)")
    elif row.r60 < -0.10:
        s -= 6; sig.append(f"60일 수익률 {row.r60*100:+.0f}% (약한 모멘텀)")
    return float(np.clip(s, 0, 100)), sig


def model(alpha):
    return GradientBoostingRegressor(loss="quantile", alpha=alpha, n_estimators=150, max_depth=3,
                                     learning_rate=0.05, subsample=0.8, random_state=0)


def rating(score):
    return "매수 유력" if score >= 65 else "관망" if score >= 50 else "주의"


def build_market(items):
    series = {}
    for t in items:
        for attempt in range(3):  # 일시적 오류 대비 최대 3회 재시도
            try:
                c = yf.Ticker(t).history(period="3y", auto_adjust=True)["Close"].dropna()
                c.index = c.index.tz_localize(None)
                if len(c) >= 250:
                    series[t] = c
                break
            except Exception as e:
                print("retry", t, attempt + 1, e)
                time.sleep(2)
    frames, latest = [], {}
    for t, c in series.items():
        f = features(c)
        latest[t] = f.iloc[-1]
        d = f.copy()
        d["y"] = c.shift(-HORIZON) / c - 1
        frames.append(d.dropna())
    if not frames:
        return [], {}
    ds = pd.concat(frames).sort_index().iloc[::3]  # 겹치는 기간 중복을 줄이려고 3행마다 사용
    X, y = ds[FEATS], ds["y"]
    cut, bt = int(len(ds) * 0.8), {}
    if cut > 200:  # 시간순 검증: 앞 80%로 학습, 뒤 20%로 방향 적중률 확인
        p = model(0.5).fit(X.iloc[:cut], y.iloc[:cut]).predict(X.iloc[cut:])
        bt = {"direction_acc": round(float(((p > 0) == (y.iloc[cut:] > 0)).mean()) * 100, 1),
              "base_up_rate": round(float((y.iloc[cut:] > 0).mean()) * 100, 1), "n": int(len(ds) - cut)}
    models = {a: model(a).fit(X, y) for a in (0.2, 0.5, 0.8)}

    rows = []
    for t, c in series.items():
        row = latest[t]
        xl = pd.DataFrame([row])[FEATS]
        lo, med, hi = sorted(float(models[a].predict(xl)[0]) for a in (0.2, 0.5, 0.8))
        ts, sig = tech_score(row, c)
        ms = float(np.clip(50 + med * 600, 0, 100))  # 예상 +5% → 80점
        total = round(0.5 * ts + 0.5 * ms, 1)
        rows.append({
            "ticker": t, "name": items[t], "price": round(float(c.iloc[-1]), 2),
            "chg": round(float(c.iloc[-1] / c.iloc[-2] - 1) * 100, 2),
            "score": total, "tech_score": round(ts, 1), "ml_score": round(ms, 1), "rating": rating(total),
            "exp_median": round(med * 100, 1), "exp_low": round(lo * 100, 1), "exp_high": round(hi * 100, 1),
            "signals": sig, "spark": [round(float(v), 2) for v in c.iloc[-60:]],
        })
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows, bt


def main():
    kst = timezone(timedelta(hours=9))
    out = {"updated": datetime.now(kst).isoformat(timespec="minutes"), "horizon_days": HORIZON,
           "sample": False, "markets": {}, "backtest": {}}
    for mkt, items in UNIVERSE.items():
        out["markets"][mkt], out["backtest"][mkt] = build_market(items)
        print(mkt, len(out["markets"][mkt]), "종목 완료")
    if not any(out["markets"].values()):
        sys.exit("시세를 한 종목도 받지 못했어요. 네트워크/티커를 확인하세요.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
