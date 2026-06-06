# -*- coding: utf-8 -*-
"""
Weather-risk Demand Dashboard  (v4)

用途：
1. 展示 monthly sales forecasting 結果
2. 顯示 weather-risk indicators
3. 比較 Baseline / Enhanced model performance
4. 作為 Future Application / Prototype Demo

v4 修正重點：
1. load_data() 改為傳入路徑參數，避免 @st.cache_data closure 快取失效問題。
2. 每個 st.pyplot() 後呼叫 plt.close() 防止 matplotlib figure 記憶體洩漏。
3. filtered_modeling / filtered_prediction 命中多筆時顯示警告。
4. model_name / feature_set 選單依已選門市與商品交叉過濾。
5. 讀取 CSV 後驗證必要欄位是否存在，缺欄位時給出清楚錯誤訊息。
6. test set 年份改為動態取得，不再硬式編碼 2025。
"""

# =========================================================
# 0. 匯入套件
# =========================================================

import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


# =========================================================
# 1. Streamlit 頁面設定
# =========================================================

st.set_page_config(
    page_title="Weather-risk Demand Dashboard",
    layout="wide"
)

st.title("天氣風險需求預測 Dashboard")
st.caption("民生必需品月銷售量預測之未來應用原型")

# Demo 提醒
st.info(
    "Demo 提示：建議選擇 **2025 年** 資料查看預測結果，"
    "因為 2025 是本研究的 out-of-sample test set；"
    "2022–2024 則為模型訓練期間。"
)


# =========================================================
# 2. 設定資料路徑：相對路徑
# =========================================================

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

modeling_file = os.path.join(
    BASE_DIR,
    "weather_warning_sales_monthly_modeling_table.csv"
)

compare_file = os.path.join(
    BASE_DIR,
    "monthly_model_comparison_baseline_full_reduced.csv"
)

prediction_file = os.path.join(
    BASE_DIR,
    "monthly_prediction_result_baseline_full_reduced.csv"
)


# =========================================================
# 3. 讀取資料
# =========================================================

# 修正：將路徑作為參數傳入，讓 @st.cache_data 能正確以參數做快取 key
@st.cache_data
def load_data(mf: str, cf: str, pf: str):
    modeling_df  = pd.read_csv(mf, encoding="utf-8-sig")
    compare_df   = pd.read_csv(cf, encoding="utf-8-sig")
    prediction_df = pd.read_csv(pf, encoding="utf-8-sig")
    return modeling_df, compare_df, prediction_df


# 修正：讀取後驗證必要欄位是否存在
MODELING_REQUIRED_COLS = {
    "district", "product", "store_id", "year", "month",
    "rain_sum_month", "rain_max_day_month", "heavy_rain_days_month",
    "wind_gust_max_month", "typhoon_alert_days_month", "has_typhoon_alert_month"
}
COMPARE_REQUIRED_COLS  = {"model_name", "feature_set", "RMSE", "R2"}
PREDICTION_REQUIRED_COLS = {
    "district", "product", "store_id", "year", "month",
    "model_name", "feature_set", "y_true", "y_pred", "error", "abs_error"
}


def validate_columns(df: pd.DataFrame, required: set, label: str):
    missing = required - set(df.columns)
    if missing:
        st.error(
            f"❌ **{label}** 缺少必要欄位：{sorted(missing)}\n\n"
            "請確認 CSV 欄位名稱是否正確（注意大小寫）。"
        )
        st.stop()


try:
    modeling_df, compare_df, prediction_df = load_data(
        modeling_file, compare_file, prediction_file
    )
    validate_columns(modeling_df,   MODELING_REQUIRED_COLS,   "modeling table")
    validate_columns(compare_df,    COMPARE_REQUIRED_COLS,    "model comparison")
    validate_columns(prediction_df, PREDICTION_REQUIRED_COLS, "prediction result")

except FileNotFoundError as e:
    st.error(
        "❌ 資料讀取失敗。\n\n"
        "請確認以下三個 CSV 檔案是否與此程式放在同一個資料夾：\n\n"
        "- weather_warning_sales_monthly_modeling_table.csv\n"
        "- monthly_model_comparison_baseline_full_reduced.csv\n"
        "- monthly_prediction_result_baseline_full_reduced.csv"
    )
    st.exception(e)
    st.stop()

except Exception as e:
    st.error("❌ 資料讀取時發生未預期的錯誤。")
    st.exception(e)
    st.stop()


# =========================================================
# 4. 動態取得 test set 年份
# =========================================================

# 修正：不再硬式編碼 2025，改為動態取得 prediction_df 中存在的年份
TEST_YEARS = set(prediction_df["year"].unique())


# =========================================================
# 5. Sidebar 篩選條件
# =========================================================

st.sidebar.header("篩選條件")

selected_district = st.sidebar.selectbox(
    "選擇行政區",
    sorted(modeling_df["district"].unique())
)

selected_product = st.sidebar.selectbox(
    "選擇商品",
    sorted(modeling_df["product"].unique())
)

selected_store = st.sidebar.selectbox(
    "選擇門市",
    sorted(
        modeling_df[
            modeling_df["district"] == selected_district
        ]["store_id"].unique()
    )
)

# 修正：model_name / feature_set 依已選門市與商品交叉過濾，避免選到無資料的組合
pred_filtered_for_sidebar = prediction_df[
    (prediction_df["store_id"] == selected_store) &
    (prediction_df["product"]  == selected_product)
]

available_models = sorted(pred_filtered_for_sidebar["model_name"].unique())
if not available_models:
    available_models = sorted(prediction_df["model_name"].unique())

selected_model = st.sidebar.selectbox("選擇模型", available_models)

available_feature_sets = sorted(
    pred_filtered_for_sidebar[
        pred_filtered_for_sidebar["model_name"] == selected_model
    ]["feature_set"].unique()
)
if not available_feature_sets:
    available_feature_sets = sorted(prediction_df["feature_set"].unique())

selected_feature_set = st.sidebar.selectbox(
    "選擇特徵組合",
    available_feature_sets
)

selected_year = st.sidebar.selectbox(
    "選擇年份",
    sorted(modeling_df["year"].unique())
)

selected_month = st.sidebar.selectbox(
    "選擇月份",
    sorted(modeling_df["month"].unique())
)

st.sidebar.markdown("---")

test_years_str = "、".join(str(y) for y in sorted(TEST_YEARS))
st.sidebar.info(
    f"📌 **資料說明**\n\n"
    f"- 天氣風險指標：所有年份皆可查詢\n"
    f"- 銷售預測結果：**僅 {test_years_str} 年 test set** 有預測值\n"
    f"- 其餘年份為模型訓練期間"
)


# =========================================================
# 6. 篩選 Modeling Table
# =========================================================

filtered_modeling = modeling_df[
    (modeling_df["year"]      == selected_year) &
    (modeling_df["month"]     == selected_month) &
    (modeling_df["district"]  == selected_district) &
    (modeling_df["store_id"]  == selected_store) &
    (modeling_df["product"]   == selected_product)
].copy()


# =========================================================
# 7. 篩選 Prediction Result
# =========================================================

filtered_prediction = prediction_df[
    (prediction_df["year"]         == selected_year) &
    (prediction_df["month"]        == selected_month) &
    (prediction_df["district"]     == selected_district) &
    (prediction_df["store_id"]     == selected_store) &
    (prediction_df["product"]      == selected_product) &
    (prediction_df["model_name"]   == selected_model) &
    (prediction_df["feature_set"]  == selected_feature_set)
].copy()


# =========================================================
# 8. Dashboard 摘要區
# =========================================================

st.subheader("查詢情境")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("年份",  selected_year)
col2.metric("月份",  selected_month)
col3.metric("行政區", selected_district)
col4.metric("門市",  selected_store)
col5.metric("商品",  selected_product)


# =========================================================
# 9. Weather-risk Indicators
# =========================================================

st.subheader("天氣風險指標")

if len(filtered_modeling) == 0:
    st.warning("目前篩選條件下找不到 modeling data，請確認篩選組合是否正確。")

else:
    # 修正：命中多筆時顯示警告，明確告知只取第一筆
    if len(filtered_modeling) > 1:
        st.warning(
            f"⚠️ 此篩選條件找到 {len(filtered_modeling)} 筆資料，"
            "目前只顯示第一筆，請確認資料是否有重複。"
        )

    row = filtered_modeling.iloc[0]

    w1, w2, w3, w4, w5, w6 = st.columns(6)

    w1.metric("月累積雨量",    f"{row['rain_sum_month']:.1f} mm")
    w2.metric("最大單日雨量",  f"{row['rain_max_day_month']:.1f} mm")
    w3.metric("大雨天數",      int(row["heavy_rain_days_month"]))
    w4.metric("最大瞬間風",    f"{row['wind_gust_max_month']:.1f} m/s")
    w5.metric("颱風警報天數",  int(row["typhoon_alert_days_month"]))
    w6.metric("是否為颱風月",  int(row["has_typhoon_alert_month"]))

    # 簡易 weather-risk score（Demo 用，非正式商業規則）
    risk_score = 0

    if row["has_typhoon_alert_month"] == 1:
        risk_score += 2
    if row["heavy_rain_days_month"] >= 1:
        risk_score += 1
    if row["rain_max_day_month"] >= 50:
        risk_score += 1
    if row["wind_gust_max_month"] >= 15:
        risk_score += 1

    if risk_score >= 4:
        risk_level = "高風險"
        risk_msg   = "本月屬於高天氣風險月份，建議提高安全庫存，並優先關注民生必需品補貨。"
        st.error(f"風險等級：{risk_level} — {risk_msg}")
    elif risk_score >= 2:
        risk_level = "中風險"
        risk_msg   = "本月屬於中度天氣風險月份，建議密切監控銷售變化與補貨狀況。"
        st.warning(f"風險等級：{risk_level} — {risk_msg}")
    else:
        risk_level = "低風險"
        risk_msg   = "本月天氣風險較低，建議維持一般補貨策略。"
        st.success(f"風險等級：{risk_level} — {risk_msg}")


# =========================================================
# 10. Sales Forecast Result
# =========================================================

st.subheader("銷售預測結果")

# 修正：改用動態取得的 TEST_YEARS 判斷，不再硬式編碼 2025
if selected_year not in TEST_YEARS:
    st.info(
        f"ℹ️ 目前選擇的是 {selected_year} 年，屬於模型訓練資料期間。\n\n"
        f"銷售預測結果僅涵蓋 **{test_years_str} 年 test set**，"
        "請切換至對應年份查詢 y_true、y_pred 與預測誤差。"
    )

elif len(filtered_prediction) == 0:
    st.info(
        "ℹ️ 目前篩選條件下找不到預測結果。\n\n"
        "請確認行政區、門市、商品、模型與特徵組合是否正確。"
    )

else:
    # 修正：命中多筆時顯示警告
    if len(filtered_prediction) > 1:
        st.warning(
            f"⚠️ 此篩選條件找到 {len(filtered_prediction)} 筆預測資料，"
            "指標只顯示第一筆，請確認資料是否有重複。"
        )

    pred = filtered_prediction.iloc[0]

    p1, p2, p3, p4 = st.columns(4)

    p1.metric("實際銷售量", f"{pred['y_true']:.0f}")
    p2.metric("預測銷售量", f"{pred['y_pred']:.0f}")
    p3.metric("預測誤差",   f"{pred['error']:.0f}")
    p4.metric("絕對誤差",   f"{pred['abs_error']:.0f}")

    st.write("Prediction Detail")
    st.dataframe(filtered_prediction)


# =========================================================
# 11. Model Performance Comparison
# =========================================================

st.subheader("模型績效比較")

st.write("以下表格顯示不同模型與特徵組合的 MAE、RMSE 與 R²。")
st.dataframe(compare_df)

plot_compare_df = compare_df.copy()
plot_compare_df["label"] = (
    plot_compare_df["model_name"].astype(str)
    + "\n"
    + plot_compare_df["feature_set"].astype(str)
)

# ---------------------------------------------------------
# 11-1. RMSE Comparison
# ---------------------------------------------------------

st.markdown("### RMSE Comparison")

fig1, ax1 = plt.subplots(figsize=(10, 5))

bars1 = ax1.bar(plot_compare_df["label"], plot_compare_df["RMSE"])
ax1.set_ylabel("RMSE")
ax1.set_title("RMSE Comparison (lower is better)")
ax1.tick_params(axis="x", rotation=45)

for bar, val in zip(bars1, plot_compare_df["RMSE"]):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{val:.0f}",
        ha="center", va="bottom", fontsize=9
    )

fig1.tight_layout()
st.pyplot(fig1)
plt.close(fig1)  # 修正：釋放 figure 記憶體


# ---------------------------------------------------------
# 11-2. R² Comparison
# ---------------------------------------------------------

st.markdown("### R² Comparison")

fig2, ax2 = plt.subplots(figsize=(10, 5))

bars2 = ax2.bar(plot_compare_df["label"], plot_compare_df["R2"])
ax2.set_ylabel("R²")
ax2.set_title("R² Comparison (higher is better)")
ax2.tick_params(axis="x", rotation=45)

for bar, val in zip(bars2, plot_compare_df["R2"]):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{val:.3f}",
        ha="center", va="bottom", fontsize=9
    )

fig2.tight_layout()
st.pyplot(fig2)
plt.close(fig2)  # 修正：釋放 figure 記憶體


# =========================================================
# 12. Actual vs Predicted for Selected Model
# =========================================================

st.subheader("實際值 vs 預測值")

st.write(
    f"此圖固定使用 **{test_years_str} 年 test set**，"
    "用來觀察所選模型的預測值是否接近真實銷售量。"
)

plot_df = prediction_df[
    (prediction_df["year"].isin(TEST_YEARS)) &
    (prediction_df["model_name"]  == selected_model) &
    (prediction_df["feature_set"] == selected_feature_set)
].copy()

if len(plot_df) > 0:
    fig3, ax3 = plt.subplots(figsize=(6, 6))

    ax3.scatter(plot_df["y_true"], plot_df["y_pred"], alpha=0.7)

    min_val = min(plot_df["y_true"].min(), plot_df["y_pred"].min())
    max_val = max(plot_df["y_true"].max(), plot_df["y_pred"].max())

    ax3.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="gray")
    ax3.set_xlabel("Actual Sales Quantity")
    ax3.set_ylabel("Predicted Sales Quantity")
    ax3.set_title(f"Actual vs Predicted\n{selected_model} - {selected_feature_set}")
    ax3.grid(alpha=0.3)

    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)  # 修正：釋放 figure 記憶體

else:
    st.info("No prediction data available for this model and feature set.")


# =========================================================
# 13. Research Interpretation
# =========================================================

st.subheader("研究結果解讀")

st.markdown(
    """
    **重點解讀：**

    - **Random Forest Baseline** 取得最佳整體預測表現（RMSE 最低）。
    - **Full Enhanced** 並未穩定提升模型效果，顯示在月資料層級下投入過多天氣特徵反而引入雜訊（Feature Paradox）。
    - **Reduced Enhanced** 在 Linear Regression 與 Ridge Regression 中帶來有限但具體的小幅改善。
    - 在月資料層級設定下，**門市與產品本身屬性**對銷售的影響遠大於天氣變化（Structural Dominance）。
    - 月度聚合資料會撫平颱風來臨前 1–3 天的短期搶購尖峰，導致極端高點低估（Peak Smoothing）。
    - 未來若能取得 **daily POS sales data**，本架構更適合進一步捕捉事件驅動需求變化。
    """
)


# =========================================================
# 14. Future Application Note
# =========================================================

st.subheader("未來應用方向")

st.markdown(
    """
    本 dashboard 定位為 **Future Application / Prototype Demo**，
    展示本研究方法如何轉化為實務上的需求預測與補貨決策輔助工具。

    未來若能取得 daily POS sales data，本架構可進一步延伸為：

    - 每日事件驅動需求預測
    - 颱風期間需求異常上升偵測
    - 門市層級補貨建議
    - 即時 weather-risk 監控
    """
)
