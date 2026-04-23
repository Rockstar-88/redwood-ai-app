
import os
import numpy as np
import pandas as pd
import streamlit as st
import os
from openai import OpenAI

st.set_page_config(page_title="레드우드 홍보물 추천 AI", page_icon="📣", layout="wide")


def get_openai_client():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        return OpenAI(api_key=api_key)
    except Exception:
        return None


def generate_gpt_comment(industry, age, goal, top_items, reason_text):
    client = get_openai_client()
    if client is None:
        return "OPENAI_API_KEY가 설정되지 않았거나 읽히지 않았습니다."

    prompt = f"""
너는 광고회사 기획자이자 카피라이터다.

아래 정보를 바탕으로 실제 현장에서 바로 쓸 수 있는 홍보 문구를 작성해라.

업종: {industry}
타겟 연령: {age}
목표: {goal}
추천 제작물 TOP3: {top_items}
기존 추천 이유: {reason_text}

반드시 아래 형식으로 작성해라.

[추천 해석]
- 왜 이런 제작물이 적합한지 2문장

[메인 카피 3개]
1.
2.
3.

[실행 아이디어]
- 1위 제작물 기준으로 바로 실행 가능한 아이디어 3개

문장은 너무 길지 않게, 실제 광고 문구처럼 자연스럽고 설득력 있게 작성해라.
"""
    try:
        response = client.responses.create(
            model="gpt-5.2",
            input=prompt
        )
        return response.output_text
    except Exception as e:
        return f"GPT 호출 중 오류가 발생했습니다: {e}"

# -----------------------------
# Utilities
# -----------------------------
def normalize_series(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").fillna(0)
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series([3.0] * len(s), index=s.index)
    return 1 + 4 * (s - mn) / (mx - mn)

def safe_read_excel(path, **kwargs):
    if not os.path.exists(path):
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")
    return pd.read_excel(path, **kwargs)

# -----------------------------
# Load raw uploaded data
# -----------------------------
@st.cache_data
def load_age_source_data(base_dir="."):
    age_labels = ['만10-19세', '만20-29세', '만30-39세', '만40-49세', '만50-59세', '만60-69세', '만70세이상']

    sns_path = os.path.join(base_dir, "SNS_이용현황_20260421120741.xlsx")
    acct_path = os.path.join(base_dir, "주로_이용하는_SNS_계정_123순위_20260421120814.xlsx")
    app_path = os.path.join(base_dir, "자주_이용하는_스마트기기_애플리케이션_이용_123순위_20260421120802.xlsx")

    sns_raw = safe_read_excel(sns_path, sheet_name="데이터", header=[0, 1, 2])
    sns_raw.columns = ['|'.join([str(x) for x in col]) for col in sns_raw.columns]
    sns_age = sns_raw[sns_raw.iloc[:, 1].isin(age_labels)].copy()
    sns_age = sns_age[[sns_raw.columns[1]] + [c for c in sns_raw.columns if c.startswith('2025|')]].copy()
    sns_age.rename(columns={sns_raw.columns[1]: '연령대'}, inplace=True)

    for c in sns_age.columns[1:]:
        sns_age[c] = pd.to_numeric(sns_age[c], errors="coerce").fillna(0)

    weights = {
        '하루 5회 이상 (%)': 8,
        '하루 3~4회 (%)': 6,
        '하루 1~2회 (%)': 4,
        '1주일에 5 ~ 6회 (%)': 3,
        '1주일에 3 ~ 4회 (%)': 2,
        '1주일에 1 ~ 2회 정도 (%)': 1,
        '월 1 ~ 3회 (%)': 0.5,
        '월 1회 미만 (%)': 0.25
    }

    activity_scores = []
    for _, row in sns_age.iterrows():
        total = 0
        for suffix, weight in weights.items():
            cols = [c for c in sns_age.columns if c.endswith(suffix)]
            if cols:
                total += row[cols[0]] * weight
        activity_scores.append(total)
    sns_age["sns_activity_raw"] = activity_scores

    acct_raw = safe_read_excel(acct_path, sheet_name="데이터", header=[0, 1, 2])
    acct_raw.columns = ['|'.join([str(x) for x in col]) for col in acct_raw.columns]
    acct_age = acct_raw[acct_raw.iloc[:, 1].isin(age_labels)].copy()
    acct_age = acct_age[[acct_raw.columns[1]] + [c for c in acct_age.columns if '2025|' in c]].copy()
    acct_age.rename(columns={acct_raw.columns[1]: '연령대'}, inplace=True)
    insta_col = [c for c in acct_age.columns if '인스타그램' in c][0]
    acct_age["instagram_share_raw"] = pd.to_numeric(acct_age[insta_col], errors="coerce").fillna(0)

    app_raw = safe_read_excel(app_path, sheet_name="데이터", header=[0, 1, 2])
    app_raw.columns = ['|'.join([str(x) for x in col]) for col in app_raw.columns]
    app_age = app_raw[app_raw.iloc[:, 1].isin(age_labels)].copy()
    app_age = app_age[[app_raw.columns[1]] + [c for c in app_age.columns if '2025|' in c]].copy()
    app_age.rename(columns={app_raw.columns[1]: '연령대'}, inplace=True)

    def find_col(keyword: str) -> str:
        return [c for c in app_age.columns if keyword in c][0]

    col_map = {
        "video_app_raw": find_col("방송/동영상"),
        "portal_app_raw": find_col("포털애플리케이션"),
        "education_app_raw": find_col("교육(인터넷 강의"),
        "social_app_raw": find_col("소셜네트워킹/커뮤니티"),
    }
    for new_name, source_col in col_map.items():
        app_age[new_name] = pd.to_numeric(app_age[source_col], errors="coerce").fillna(0)

    age_df = (
        sns_age[["연령대", "sns_activity_raw"]]
        .merge(acct_age[["연령대", "instagram_share_raw"]], on="연령대")
        .merge(app_age[["연령대"] + list(col_map.keys())], on="연령대")
    )

    band_map = {
        "10~20대": ["만10-19세"],
        "20~30대": ["만20-29세"],
        "40~50대": ["만40-49세", "만50-59세"],
        "60대+": ["만60-69세", "만70세이상"],
    }

    grouped_rows = []
    for band, labels in band_map.items():
        sub = age_df[age_df["연령대"].isin(labels)]
        grouped_rows.append({
            "연령": band,
            "sns_activity_raw": sub["sns_activity_raw"].mean(),
            "instagram_share_raw": sub["instagram_share_raw"].mean(),
            "video_app_raw": sub["video_app_raw"].mean(),
            "portal_app_raw": sub["portal_app_raw"].mean(),
            "education_app_raw": sub["education_app_raw"].mean(),
            "social_app_raw": sub["social_app_raw"].mean(),
        })

    grouped = pd.DataFrame(grouped_rows)
    for col in grouped.columns[1:]:
        grouped[col.replace("_raw", "_score")] = normalize_series(grouped[col]).round(2)

    # Convert to 5-dim age profile
    grouped["시각 중요"] = ((grouped["instagram_share_score"] + grouped["video_app_score"]) / 2).round(2)
    grouped["정보 필요"] = ((grouped["portal_app_score"] + grouped["education_app_score"]) / 2).round(2)
    grouped["즉시 행동"] = ((grouped["sns_activity_score"] + grouped["video_app_score"]) / 2).round(2)
    grouped["지역 중요"] = ((grouped["portal_app_score"] + (6 - grouped["video_app_score"])) / 2).round(2)
    grouped["신뢰 필요"] = ((grouped["portal_app_score"] + grouped["education_app_score"] + (6 - grouped["sns_activity_score"])) / 3).round(2)

    return grouped

@st.cache_data
def load_trend_source_data(base_dir="."):
    trend_files = {
        "카페": "카페 키워드 검색.xlsx",
        "학원": "학원 키워드 검색.xlsx",
        "요양": "요양원 키워드 검색.xlsx",
    }

    rows = []
    for 업종, filename in trend_files.items():
        path = os.path.join(base_dir, filename)
        raw = safe_read_excel(path, sheet_name="개요", header=None)
        data = raw.iloc[7:].copy()
        data.columns = ["날짜1", "그룹1", "날짜2", "그룹2"]
        data["그룹1"] = pd.to_numeric(data["그룹1"], errors="coerce")
        data["그룹2"] = pd.to_numeric(data["그룹2"], errors="coerce")

        rows.append({
            "업종": 업종,
            "그룹1_연평균": float(data["그룹1"].mean()),
            "그룹2_연평균": float(data["그룹2"].mean()),
            "그룹1_최근30일평균": float(data["그룹1"].tail(30).mean()),
            "그룹2_최근30일평균": float(data["그룹2"].tail(30).mean()),
            "종합_연평균": float(data[["그룹1", "그룹2"]].mean(axis=1).mean()),
        })

    trend_df = pd.DataFrame(rows)
    for col in ["그룹1_연평균", "그룹2_연평균", "그룹1_최근30일평균", "그룹2_최근30일평균", "종합_연평균"]:
        trend_df[col.replace("평균", "점수")] = normalize_series(trend_df[col]).round(2)

    return trend_df

# -----------------------------
# Base profiles
# -----------------------------
def get_industry_profile(industry: str) -> dict:
    # Baseline semantic profile, later nudged by raw trend scores
    baseline = {
        "카페": {"시각 중요": 5.0, "정보 필요": 2.0, "즉시 행동": 5.0, "지역 중요": 4.0, "신뢰 필요": 2.0},
        "학원": {"시각 중요": 2.0, "정보 필요": 5.0, "즉시 행동": 2.0, "지역 중요": 5.0, "신뢰 필요": 5.0},
        "요양": {"시각 중요": 2.0, "정보 필요": 5.0, "즉시 행동": 1.0, "지역 중요": 4.0, "신뢰 필요": 5.0},
    }
    return baseline[industry].copy()

def get_goal_profile(goal: str) -> dict:
    goal_profiles = {
        "신규고객": {"시각 중요": 5.0, "정보 필요": 2.0, "즉시 행동": 5.0, "지역 중요": 3.0, "신뢰 필요": 2.0},
        "정보전달": {"시각 중요": 2.0, "정보 필요": 5.0, "즉시 행동": 2.0, "지역 중요": 3.0, "신뢰 필요": 4.0},
        "신뢰형성": {"시각 중요": 2.0, "정보 필요": 5.0, "즉시 행동": 1.0, "지역 중요": 3.0, "신뢰 필요": 5.0},
    }
    return goal_profiles[goal].copy()

def get_product_profiles() -> pd.DataFrame:
    return pd.DataFrame([
        {"제작물": "인스타 콘텐츠", "시각 중요": 5, "정보 필요": 2, "즉시 행동": 4, "지역 중요": 3, "신뢰 필요": 2},
        {"제작물": "디지털 포스터", "시각 중요": 4, "정보 필요": 2, "즉시 행동": 3, "지역 중요": 3, "신뢰 필요": 2},
        {"제작물": "전단지", "시각 중요": 2, "정보 필요": 3, "즉시 행동": 4, "지역 중요": 5, "신뢰 필요": 3},
        {"제작물": "리플렛", "시각 중요": 2, "정보 필요": 5, "즉시 행동": 2, "지역 중요": 4, "신뢰 필요": 5},
        {"제작물": "배너", "시각 중요": 3, "정보 필요": 2, "즉시 행동": 4, "지역 중요": 5, "신뢰 필요": 2},
        {"제작물": "현수막", "시각 중요": 3, "정보 필요": 2, "즉시 행동": 5, "지역 중요": 5, "신뢰 필요": 2},
        {"제작물": "유튜브 숏츠", "시각 중요": 5, "정보 필요": 3, "즉시 행동": 5, "지역 중요": 2, "신뢰 필요": 2},
    ])

def adjust_industry_profile_with_trend(industry: str, trend_df: pd.DataFrame) -> dict:
    profile = get_industry_profile(industry)
    row = trend_df[trend_df["업종"] == industry].iloc[0]

    # Raw trend signals nudge the baseline without fully replacing it
    if industry == "카페":
        profile["시각 중요"] = round(min(5, profile["시각 중요"] * 0.7 + row["그룹2_연점수"] * 0.3), 2)
        profile["즉시 행동"] = round(min(5, profile["즉시 행동"] * 0.75 + row["그룹1_최근30일점수"] * 0.25), 2)
        profile["정보 필요"] = round(max(1, profile["정보 필요"] * 0.8 + row["그룹1_연점수"] * 0.2), 2)
    elif industry == "학원":
        profile["정보 필요"] = round(min(5, profile["정보 필요"] * 0.75 + row["그룹2_연점수"] * 0.25), 2)
        profile["신뢰 필요"] = round(min(5, profile["신뢰 필요"] * 0.8 + row["그룹1_연점수"] * 0.2), 2)
        profile["지역 중요"] = round(min(5, profile["지역 중요"] * 0.9 + 0.5), 2)
    elif industry == "요양":
        profile["정보 필요"] = round(min(5, profile["정보 필요"] * 0.75 + row["그룹2_연점수"] * 0.25), 2)
        profile["신뢰 필요"] = round(min(5, profile["신뢰 필요"] * 0.75 + row["그룹1_연점수"] * 0.25), 2)
        profile["지역 중요"] = round(min(5, profile["지역 중요"] * 0.85 + row["종합_연점수"] * 0.15), 2)
    return profile

def get_age_profile(age_label: str, age_df: pd.DataFrame) -> dict:
    row = age_df[age_df["연령"] == age_label].iloc[0]
    return {
        "시각 중요": float(row["시각 중요"]),
        "정보 필요": float(row["정보 필요"]),
        "즉시 행동": float(row["즉시 행동"]),
        "지역 중요": float(row["지역 중요"]),
        "신뢰 필요": float(row["신뢰 필요"]),
    }

def build_customer_profile(industry: str, age_label: str, goal: str, age_df: pd.DataFrame, trend_df: pd.DataFrame) -> dict:
    industry_profile = adjust_industry_profile_with_trend(industry, trend_df)
    age_profile = get_age_profile(age_label, age_df)
    goal_profile = get_goal_profile(goal)

    # Weighted blend
    dims = ["시각 중요", "정보 필요", "즉시 행동", "지역 중요", "신뢰 필요"]
    final_profile = {}
    for dim in dims:
        final_profile[dim] = round(
            industry_profile[dim] * 0.45 +
            age_profile[dim] * 0.30 +
            goal_profile[dim] * 0.25,
            2
        )
    return final_profile, industry_profile, age_profile, goal_profile

def score_products(customer_profile: dict, product_df: pd.DataFrame) -> pd.DataFrame:
    dims = ["시각 중요", "정보 필요", "즉시 행동", "지역 중요", "신뢰 필요"]
    scores = []
    for _, row in product_df.iterrows():
        score = sum(customer_profile[dim] * row[dim] for dim in dims)
        scores.append(score)
    result = product_df.copy()
    result["점수"] = np.round(scores, 2)
    result = result.sort_values("점수", ascending=False).reset_index(drop=True)
    return result

def reason_text(top_product: str, industry: str, age_label: str, goal: str, customer_profile: dict) -> str:
    # Select top 2 needs
    dims_sorted = sorted(customer_profile.items(), key=lambda x: x[1], reverse=True)
    top_dims = [dims_sorted[0][0], dims_sorted[1][0]]

    dim_explain = {
        "시각 중요": "시각적으로 먼저 눈에 띄어야 하는 조건",
        "정보 필요": "자세한 설명이 중요한 조건",
        "즉시 행동": "보고 바로 문의·방문으로 이어져야 하는 조건",
        "지역 중요": "동네·생활권 안에서 자주 노출되어야 하는 조건",
        "신뢰 필요": "믿고 선택할 수 있게 설명과 안정감이 필요한 조건",
    }

    return (
        f"{industry} 업종에서 {age_label} 타겟에게 {goal} 목적을 달성하려면 "
        f"'{top_dims[0]}'과 '{top_dims[1]}'이 특히 중요합니다. "
        f"그래서 {top_product}이(가) 가장 높은 점수를 받았습니다. "
        f"이 조합은 {dim_explain[top_dims[0]]}과 "
        f"{dim_explain[top_dims[1]]}을 동시에 만족시키는 방향입니다."
    )


def build_reason_text(top_product: str, industry: str, age_label: str, goal: str, customer_profile: dict, age_df: pd.DataFrame, trend_df: pd.DataFrame) -> str:
    age_row = age_df[age_df["연령"] == age_label].iloc[0]
    trend_row = trend_df[trend_df["업종"] == industry].iloc[0]

    dims_sorted = sorted(customer_profile.items(), key=lambda x: x[1], reverse=True)
    top1, top2 = dims_sorted[0], dims_sorted[1]

    dim_label = {
        "시각 중요": "시각 자극",
        "정보 필요": "정보 전달",
        "즉시 행동": "즉시 반응",
        "지역 중요": "지역 노출",
        "신뢰 필요": "신뢰 형성",
    }

    return (
        f"{industry} 업종의 최근 데이터에서는 그룹1 최근 30일 평균이 {trend_row['그룹1_최근30일평균']:.2f}, "
        f"그룹2 최근 30일 평균이 {trend_row['그룹2_최근30일평균']:.2f}로 나타났습니다. "
        f"또한 {age_label}의 SNS 활동 raw 값은 {age_row['sns_activity_raw']:.2f}, "
        f"동영상 앱 raw 값은 {age_row['video_app_raw']:.2f}입니다. "
        f"이 입력값을 반영한 결과 최종 고객 성향에서 '{dim_label[top1[0]]}'({top1[1]:.2f})와 "
        f"'{dim_label[top2[0]]}'({top2[1]:.2f})가 가장 높게 나왔고, "
        f"그 조건을 가장 잘 만족한 제작물이 {top_product}입니다."
    )

def content_idea(industry: str, product: str) -> str:
    ideas = {
        ("카페", "인스타 콘텐츠"): "감성 컷 3장 + 대표 메뉴 1장 + 위치/분위기 한 줄 카피",
        ("카페", "유튜브 숏츠"): "입구-주문-음료 클로즈업-좌석 분위기 15초 구성",
        ("카페", "배너"): "신메뉴/오픈 이벤트 중심의 짧고 강한 메시지",
        ("학원", "리플렛"): "수업 특징, 시간표, 강사진, 합격/성과 포인트를 한 장에 정리",
        ("학원", "전단지"): "학기 시작/방학 특강/상담 안내 중심의 지역 배포용 문안",
        ("학원", "유튜브 숏츠"): "공부 팁, 학습 분위기, 학생 후기 한 컷씩 짧게 편집",
        ("요양", "리플렛"): "시설 소개, 돌봄 내용, 비용, 상담 연락처를 신뢰감 있게 정리",
        ("요양", "현수막"): "지역 주민 대상 상담/입소 문의 메시지 중심",
        ("요양", "전단지"): "주변 병원/약국/복지시설 연계 배포용 정보형 구성",
    }
    return ideas.get((industry, product), f"{industry} 업종에 맞는 {product} 중심 홍보안 예시")

# -----------------------------
# UI
# -----------------------------
st.title("📣 레드우드 홍보물 추천 AI")
st.caption("업종 + 연령 + 목표를 선택하면, 실데이터 기반으로 홍보 제작물 TOP 3를 추천합니다.")

with st.sidebar:
    st.subheader("입력")
    industry = st.selectbox("업종", ["카페", "학원", "요양"])
    age_label = st.selectbox("연령대", ["10~20대", "20~30대", "40~50대", "60대+"])
    goal = st.selectbox("목표", ["신규고객", "정보전달", "신뢰형성"])
    show_raw = st.checkbox("원본 데이터 표 보기", value=False)
    run = st.button("추천 받기", use_container_width=True)

try:
    age_df = load_age_source_data(".")
    trend_df = load_trend_source_data(".")
except Exception as e:
    st.error("필수 엑셀 파일을 현재 폴더에서 찾지 못했거나 형식을 읽는 데 문제가 있습니다.")
    st.code(str(e))
    st.stop()

if show_raw:
    with st.expander("원본 데이터 요약 보기", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("연령 데이터 요약")
            st.dataframe(
                age_df[["연령", "sns_activity_raw", "instagram_share_raw", "video_app_raw", "portal_app_raw"]]
                .rename(columns={
                    "sns_activity_raw": "SNS활동_raw",
                    "instagram_share_raw": "인스타_raw",
                    "video_app_raw": "동영상앱_raw",
                    "portal_app_raw": "포털앱_raw",
                }),
                use_container_width=True
            )

        with col2:
            st.subheader("업종 키워드 트렌드 요약")
            st.dataframe(
                trend_df[["업종", "그룹1_연평균", "그룹2_연평균", "그룹1_최근30일평균", "그룹2_최근30일평균"]]
                .rename(columns={
                    "그룹1_연평균": "그룹1_연평균_raw",
                    "그룹2_연평균": "그룹2_연평균_raw",
                    "그룹1_최근30일평균": "그룹1_최근30_raw",
                    "그룹2_최근30일평균": "그룹2_최근30_raw",
                }),
                use_container_width=True
            )
else:
    st.caption("원본 데이터 요약 표는 왼쪽 체크박스에서 펼쳐서 볼 수 있습니다.")

if run:
    product_df = get_product_profiles()
    customer_profile, industry_profile, age_profile, goal_profile = build_customer_profile(
        industry, age_label, goal, age_df, trend_df
    )
    result_df = score_products(customer_profile, product_df)
    top3 = result_df.head(3).copy()
    top3.insert(0, "순위", range(1, len(top3) + 1))

    st.success("추천 결과가 나왔습니다.")

    a, b = st.columns([1.1, 1.4])
    with a:
        st.subheader("최종 고객 성향 점수")
        profile_df = pd.DataFrame({
            "항목": list(customer_profile.keys()),
            "최종점수": list(customer_profile.values()),
            "업종기여": [industry_profile[k] for k in customer_profile.keys()],
            "연령기여": [age_profile[k] for k in customer_profile.keys()],
            "목표기여": [goal_profile[k] for k in customer_profile.keys()],
        })
        st.dataframe(profile_df, use_container_width=True)

    with b:
        st.subheader("추천 제작물 TOP 3")
        st.dataframe(top3[["순위", "제작물", "점수"]], use_container_width=True, hide_index=True)

        best = top3.iloc[0]["제작물"]
        st.markdown("**추천 이유**")
        st.write(build_reason_text(best, industry, age_label, goal, customer_profile, age_df, trend_df))

        st.markdown("**실행 아이디어**")
        for _, row in top3.iterrows():
            st.write(f"- **{row['제작물']}**: {content_idea(industry, row['제작물'])}")


    st.markdown("### 🤖 GPT 추천 문구")
    st.caption("버튼을 누르면 추천 결과를 바탕으로 GPT가 광고 문구를 생성합니다.")
    if st.button("GPT로 추천 문구 만들기", use_container_width=True):
        with st.spinner("GPT가 문구를 생성하는 중입니다..."):
            top_items = ", ".join(top3["제작물"].tolist())
            gpt_result = generate_gpt_comment(industry, age_label, goal, top_items, reason_text)
        st.success("GPT 문구 생성이 완료되었습니다.")
        st.write(gpt_result)

    with st.expander("제작물별 전체 점수 보기"):
        all_scores = result_df[["제작물", "점수"]].copy()
        all_scores.insert(0, "순위", range(1, len(all_scores) + 1))
        st.dataframe(all_scores, use_container_width=True, hide_index=True)

    with st.expander("제작물 특성표 보기"):
        st.dataframe(product_df, use_container_width=True)

st.markdown("---")
st.caption("실행 방법: app.py와 원본 엑셀 파일들을 같은 폴더에 둔 뒤, 터미널에서 `py -m streamlit run app.py`를 실행하세요. GPT 문구 생성까지 쓰려면 OPENAI_API_KEY가 설정되어 있어야 합니다.")
