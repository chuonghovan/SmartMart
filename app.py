import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# Cấu hình trang
st.set_page_config(page_title="SmartMart DSS", layout="wide")

# ==========================================
# 1. TẠO DỮ LIỆU MẪU (MOCK DATA)
# ==========================================
@st.cache_data
def generate_mock_data():
    np.random.seed(42)
    products = [f"Item_{i:03d}" for i in range(1, 21)] # 20 sản phẩm
    
    data = {
        "Product": products,
        "Unit_Cost": np.random.uniform(10, 500, 20),
        "Annual_Demand": np.random.randint(1000, 50000, 20),
        "Current_Stock": np.random.randint(50, 1000, 20),
        "Avg_Daily_Sales": np.random.randint(5, 150, 20),
        "Max_Daily_Sales": np.random.randint(10, 200, 20)
    }
    df = pd.DataFrame(data)
    # Tính doanh thu hàng năm để phân loại ABC
    df['Annual_Revenue'] = df['Unit_Cost'] * df['Annual_Demand']
    return df

@st.cache_data
def generate_timeseries_data():
    dates = pd.date_range(start="2023-01-01", periods=90, freq="D")
    sales = np.random.normal(loc=100, scale=20, size=90).astype(int)
    return pd.DataFrame({"Date": dates, "Sales": sales})

df = generate_mock_data()
df_ts = generate_timeseries_data()

# ==========================================
# 2. HÀM TÍNH TOÁN ROP & EOQ
# ==========================================
def calculate_inventory_metrics(df, lead_time, max_lead_time, order_cost, holding_cost_rate):
    # Safety Stock (SS) = (Max Daily Sales * Max Lead Time) - (Avg Daily Sales * Avg Lead Time)
    df['Safety_Stock'] = (df['Max_Daily_Sales'] * max_lead_time) - (df['Avg_Daily_Sales'] * lead_time)
    df['Safety_Stock'] = df['Safety_Stock'].apply(lambda x: max(x, 0)) # Không để số âm
    
    # Reorder Point (ROP) = (Avg Daily Sales * Lead Time) + SS
    df['ROP'] = (df['Avg_Daily_Sales'] * lead_time) + df['Safety_Stock']
    
    # EOQ = sqrt(2 * D * S / H)
    # D: Annual Demand, S: Order Cost, H: Holding Cost per unit (Unit_Cost * holding_cost_rate)
    df['Holding_Cost'] = df['Unit_Cost'] * holding_cost_rate
    df['EOQ'] = np.sqrt((2 * df['Annual_Demand'] * order_cost) / df['Holding_Cost']).astype(int)
    
    # Tình trạng (Status)
    df['Status'] = np.where(df['Current_Stock'] <= df['ROP'], 'Cần nhập hàng ngay 🔴', 
                   np.where(df['Current_Stock'] > df['ROP'] * 3, 'Cảnh báo đọng vốn 🟡', 'Bình thường 🟢'))
    return df

def classify_abc(df):
    df = df.sort_values(by='Annual_Revenue', ascending=False).reset_index(drop=True)
    df['Cum_Rev_Pct'] = df['Annual_Revenue'].cumsum() / df['Annual_Revenue'].sum()
    
    conditions = [
        (df['Cum_Rev_Pct'] <= 0.8),
        (df['Cum_Rev_Pct'] > 0.8) & (df['Cum_Rev_Pct'] <= 0.95),
        (df['Cum_Rev_Pct'] > 0.95)
    ]
    choices = ['A', 'B', 'C']
    df['ABC_Class'] = np.select(conditions, choices, default='C')
    return df

# ==========================================
# 3. GIAO DIỆN TƯƠNG TÁC (SIDEBAR - WHAT-IF ANALYSIS)
# ==========================================
st.sidebar.header("⚙️ Bảng Điều Khiển (What-If Analysis)")
st.sidebar.markdown("Thay đổi các tham số dưới đây để xem hệ thống ra quyết định như thế nào.")

lead_time = st.sidebar.slider("Thời gian giao hàng (Lead Time) - Ngày", min_value=1, max_value=30, value=7)
max_lead_time = st.sidebar.slider("Thời gian giao hàng tối đa (Max Lead Time) - Ngày", min_value=1, max_value=45, value=10)
order_cost = st.sidebar.number_input("Chi phí 1 lần đặt hàng (S) - $", min_value=10, max_value=1000, value=200)
holding_cost_rate = st.sidebar.slider("Tỷ lệ chi phí lưu kho (Holding Cost %) - H", min_value=0.01, max_value=0.5, value=0.2)

# Áp dụng tính toán
df_processed = calculate_inventory_metrics(df, lead_time, max_lead_time, order_cost, holding_cost_rate)
df_processed = classify_abc(df_processed)

# ==========================================
# 4. DASHBOARD CHÍNH
# ==========================================
st.title("📦 Hệ thống Hỗ trợ Ra quyết định (DSS) - SmartMart")
st.markdown("Tối ưu hóa Tồn kho & Dự báo Nhu cầu Bán lẻ")

tab1, tab2, tab3 = st.tabs(["📊 Phân tích ABC & Tồn kho", "📈 Dự báo Nhu cầu (30 ngày)", "💡 Quyết định Đặt hàng (ROP & EOQ)"])

# TAB 1: Phân tích Dữ liệu & ABC
with tab1:
    st.subheader("1. Phân loại hàng hóa ABC")
    fig_abc = px.pie(df_processed, names='ABC_Class', values='Annual_Revenue', 
                     title="Tỷ trọng Doanh thu theo Phân lớp ABC (A: Cao, C: Thấp)",
                     color='ABC_Class', color_discrete_map={'A':'#EF553B', 'B':'#00CC96', 'C':'#636EFA'})
    st.plotly_chart(fig_abc, use_container_width=True)
    
    st.subheader("2. Cảnh báo rủi ro (Cháy hàng / Đọng vốn)")
    st.dataframe(df_processed[['Product', 'ABC_Class', 'Current_Stock', 'ROP', 'Status']].style.applymap(
        lambda x: 'background-color: #ffcccc' if '🔴' in str(x) else ('background-color: #ffffcc' if '🟡' in str(x) else ''), subset=['Status']
    ), use_container_width=True)

# TAB 2: Dự báo Nhu cầu
with tab2:
    st.subheader("Mô hình Dự báo 30 ngày tới (Demand Forecasting)")
    st.markdown("*(Sử dụng phương pháp Đường trung bình trượt / Hồi quy tuyến tính để mô phỏng)*")
    
    # Mô phỏng dự báo 30 ngày đơn giản
    last_date = df_ts['Date'].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30, freq="D")
    
    # Simple Moving Average làm base, cộng thêm nhiễu
    recent_mean = df_ts['Sales'].tail(14).mean()
    future_sales = np.random.normal(loc=recent_mean, scale=15, size=30).astype(int)
    
    df_future = pd.DataFrame({"Date": future_dates, "Sales": future_sales, "Type": "Dự báo (Forecast)"})
    df_ts["Type"] = "Thực tế (Actual)"
    
    df_combined = pd.concat([df_ts, df_future])
    
    fig_forecast = px.line(df_combined, x="Date", y="Sales", color="Type", 
                           title="Lịch sử Bán hàng & Dự báo Nhu cầu 30 ngày",
                           color_discrete_map={"Thực tế (Actual)": "blue", "Dự báo (Forecast)": "orange"})
    # Vẽ đường đứt nét cho dự báo
    fig_forecast.update_traces(patch={"line": {"dash": "dot"}}, selector={"legendgroup": "Dự báo (Forecast)"})
    st.plotly_chart(fig_forecast, use_container_width=True)

# TAB 3: Quyết định (Decision Engine)
with tab3:
    st.subheader("Đề xuất Tối ưu Tồn kho (Reorder Point & EOQ)")
    st.markdown("Hệ thống tự động tính toán Điểm đặt lại hàng và Số lượng đặt kinh tế dựa trên các thông số What-If bên Sidebar.")
    
    # Lọc ra các mặt hàng cần nhập ngay
    urgent_items = df_processed[df_processed['Current_Stock'] <= df_processed['ROP']]
    
    if not urgent_items.empty:
        st.error(f"⚠️ CÓ {len(urgent_items)} MẶT HÀNG CẦN NHẬP BỔ SUNG NGAY LẬP TỨC!")
        st.table(urgent_items[['Product', 'Current_Stock', 'ROP', 'Safety_Stock', 'EOQ']])
    else:
        st.success("✅ Hiện tại kho đang ở trạng thái an toàn, chưa có mặt hàng nào thủng mức ROP.")
        
    st.markdown("---")
    st.write("Bảng tính chi tiết tất cả mặt hàng:")
    st.dataframe(df_processed[['Product', 'ABC_Class', 'Current_Stock', 'ROP', 'Status']].style.map(
        lambda x: 'background-color: #ffcccc' if '🔴' in str(x) else (
            'background-color: #ffffcc' if '🟡' in str(x) else ''), subset=['Status']
    ), use_container_width=True)