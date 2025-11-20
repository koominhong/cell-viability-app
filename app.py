import streamlit as st
import pandas as pd
import numpy as np
import re
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
import plotly.graph_objects as go

# ============================================================================
# 1. 설정 및 유틸리티 함수
# ============================================================================

def parse_filename(filename: str) -> dict:
    """파일명에서 Cell Type과 Drug Name 추출"""
    name = filename.replace('.xlsx', '').replace('.xls', '').replace('.csv', '')
    
    if 'CCK8_' in name:
        try:
            after_cck8 = name.split('CCK8_', 1)[1]
            parts = after_cck8.split('_')
            cell_type = parts[0]
            drug_name = parts[1]
        except:
            cell_type = "Unknown"
            drug_name = "Unknown"
    else:
        parts = name.split('_')
        cell_type = parts[0] if len(parts) > 0 else "Unknown"
        drug_name = parts[1] if len(parts) > 1 else "Unknown"
    
    return {"cell_type": cell_type, "drug_name": drug_name}

def get_drug_profile(drug_name: str) -> dict:
    """약물 이름에 따른 프로파일 반환 (자동 설정)"""
    d_upper = drug_name.upper()
    
    if "TACROLIMUS" in d_upper:
        return {
            "vehicle": "DMSO 1%",
            "labels": ["DMSO 1%", "30 uM", "60 uM", "90 uM"],
            "unit": "uM",
            "max_conc": 90.0,
            "is_log": True
        }
    elif "GENTAMICIN" in d_upper:
        return {
            "vehicle": "CON",
            "labels": ["CON", "0.05 mg/mL", "0.5 mg/mL", "5 mg/mL"],
            "unit": "mg/mL",
            "max_conc": 5.0,
            "is_log": True
        }
    else: # Cisplatin 및 기타 기본값
        return {
            "vehicle": "PBS 1%",
            "labels": ["PBS 1%", "30 uM", "60 uM", "90 uM"],
            "unit": "uM",
            "max_conc": 90.0,
            "is_log": True
        }

def clean_label(label: str) -> str:
    """레이블 표준화 및 파싱"""
    s = str(label).strip().upper().replace(' ', '')
    
    # Vehicle 처리
    if 'CON' in s and 'PBS' not in s and 'DMSO' not in s: return "CON"
    if 'PBS' in s: return "PBS 1%"
    if 'DMSO' in s: return "DMSO 1%"
    
    # mg/mL 처리
    if 'MG' in s and ('ML' in s or '/' in s):
        match = re.search(r'([\d.]+)', s)
        if match:
            val = float(match.group(1))
            return f"{int(val) if val.is_integer() else val} mg/mL"
            
    # uM 처리
    if 'M' in s: # uM, UM, mM included generally
        match = re.search(r'([\d.]+)', s)
        if match:
            val = float(match.group(1))
            return f"{int(val) if val.is_integer() else val} uM"
            
    return str(label)

def label_to_conc(label: str) -> float:
    """레이블을 실제 숫자 농도로 변환 (Log Scale용 0 처리 포함)"""
    s = str(label).strip().upper()
    
    # Vehicle은 Log Scale 그래프를 위해 매우 작은 수(1e-9)로 치환
    if 'CON' in s or 'PBS' in s or 'DMSO' in s:
        return 1e-9
        
    # 숫자 추출
    match = re.search(r'([\d.]+)', s)
    if match:
        return float(match.group(1))
    return np.nan

# ============================================================================
# 2. 4PL 모델링
# ============================================================================

def four_param_logistic(x, bottom, top, ic50, hill_slope):
    return bottom + (top - bottom) / (1 + (x / ic50) ** hill_slope)

def fit_4pl(x_data, y_data):
    """4PL 곡선 피팅 (Monotonicity 강제 없음, 자연스러운 피팅)"""
    # 데이터 유효성 검사
    mask = (x_data > 0) & (~np.isnan(y_data))
    x = x_data[mask]
    y = y_data[mask]
    
    if len(x) < 4: return None
    
    # 초기값 설정
    y_min, y_max = np.min(y), np.max(y)
    ic50_guess = np.median(x)
    
    p0 = [y_min, y_max, ic50_guess, 1.0]
    # Bounds: Bottom(0~), Top(0~200), IC50(>0), Hill(>0 for decreasing)
    # Hill slope를 양수로 두면 식 형태에 따라 감소형이 됨 (분모가 커지므로)
    bounds = ([0, 0, 1e-9, 0.1], [150, 200, 1e6, 10])
    
    try:
        popt, _ = curve_fit(four_param_logistic, x, y, p0=p0, bounds=bounds, maxfev=5000)
        r2 = r2_score(y, four_param_logistic(x, *popt))
        return {"bottom": popt[0], "top": popt[1], "ic50": popt[2], "hill": popt[3], "r2": r2}
    except:
        return None

# ============================================================================
# 3. 데이터 처리 프로세서
# ============================================================================

def process_file(uploaded_file):
    try:
        # 파일 읽기
        xls = pd.ExcelFile(uploaded_file, engine='openpyxl')
        sheet = '분당A' if '분당A' in xls.sheet_names else xls.sheet_names[0]
        
        # C3:G48 범위 로드 (Header=Row 2(0-index))
        df = pd.read_excel(xls, sheet_name=sheet, skiprows=2, usecols="C:G", nrows=45)
        df.columns = ['Exp', 'Rep', 'Label', 'Raw', 'Ignored']
        df = df[['Label', 'Raw']].dropna()
        
        # 레이블 정리
        df['Label'] = df['Label'].apply(clean_label)
        
        # 정규화 (CON/PBS/DMSO 평균 기준)
        # Vehicle 찾기
        vehicle_mask = df['Label'].str.contains('CON|PBS|DMSO', regex=True)
        con_mean = df.loc[vehicle_mask, 'Raw'].mean()
        
        if pd.isna(con_mean) or con_mean == 0:
            return None, "Vehicle(CON/PBS/DMSO) 데이터를 찾을 수 없거나 평균이 0입니다."
            
        df['Viability'] = (df['Raw'] / con_mean) * 100
        df['Conc'] = df['Label'].apply(label_to_conc)
        
        # 요약 통계
        summary = df.groupby('Label').agg(
            Mean=('Viability', 'mean'),
            SD=('Viability', 'std'),
            Count=('Viability', 'count')
        ).reset_index()
        
        # 약물 정보 파싱
        info = parse_filename(uploaded_file.name)
        profile = get_drug_profile(info['drug_name'])
        
        return {
            "file": uploaded_file.name,
            "cell": info['cell_type'],
            "drug": info['drug_name'],
            "raw": df,
            "summary": summary,
            "profile": profile
        }, None
        
    except Exception as e:
        return None, f"파일 처리 중 오류: {str(e)}"

# ============================================================================
# 4. 그래프 시각화 함수
# ============================================================================

def plot_dose_response(datasets, is_comparison=False):
    fig = go.Figure()
    
    # 색상 팔레트
    colors = ['#FF7F0E', '#1F77B4', '#2CA02C', '#D62728', '#9467BD', '#8C564B']
    
    # 첫 번째 데이터셋을 기준으로 축 설정 (Comparison일 경우)
    base_profile = datasets[0]['profile']
    x_ticks = []
    x_tick_labels = []
    
    # X축 Ticks 설정 (Vehicle -> 1e-9)
    for label in base_profile['labels']:
        conc = label_to_conc(label)
        x_ticks.append(conc)
        x_tick_labels.append(label)
        
    for idx, data in enumerate(datasets):
        color = colors[idx % len(colors)]
        name = f"{data['cell']} - {data['drug']}" if is_comparison else "Data Points"
        
        df = data['raw']
        summary = data['summary']
        params = fit_4pl(df['Conc'].values, df['Viability'].values)
        
        # 1. 데이터 포인트 (평균 ± SD)
        # Summary의 Label 순서를 Profile 순서대로 정렬
        sorted_summary = []
        for lbl in base_profile['labels']:
            row = summary[summary['Label'] == lbl]
            if not row.empty:
                conc = label_to_conc(lbl)
                sorted_summary.append({
                    'x': conc, 
                    'y': row['Mean'].values[0],
                    'sd': row['SD'].values[0],
                    'label': lbl
                })
        
        if not sorted_summary: continue
        
        x_pts = [d['x'] for d in sorted_summary]
        y_pts = [d['y'] for d in sorted_summary]
        sd_pts = [d['sd'] for d in sorted_summary]
        txt_pts = [d['label'] for d in sorted_summary]
        
        fig.add_trace(go.Scatter(
            x=x_pts, y=y_pts,
            error_y=dict(type='data', array=sd_pts, visible=True),
            mode='markers',
            name=name,
            marker=dict(size=10, color=color),
            hovertemplate='%{text}<br>Viability: %{y:.1f}%<extra></extra>',
            text=txt_pts
        ))
        
        # 2. 4PL 피팅 곡선 (부드러운 선)
        if params:
            # X 범위 생성 (Vehicle ~ Max Conc)
            # Log scale이므로 logspace 사용 (1e-9 ~ Max)
            min_x_log = np.log10(1e-9)
            max_val = base_profile['max_conc']
            
            # Individual 모드일 땐 외삽(1.5배) 허용, Comparison은 제한
            if not is_comparison: 
                max_val *= 1.5
                
            max_x_log = np.log10(max_val)
            
            x_smooth = np.logspace(min_x_log, max_x_log, 200)
            y_smooth = four_param_logistic(x_smooth, **{k:v for k,v in params.items() if k!='r2'})
            
            line_style = dict(color=color, width=3)
            if not is_comparison: # 외삽 구간 점선 처리 등은 복잡하므로 단일선으로 처리하되 범위만 늘림
                pass
            
            fig.add_trace(go.Scatter(
                x=x_smooth, y=y_smooth,
                mode='lines',
                name=f"Fit (R²={params['r2']:.2f})" if not is_comparison else f"{name} (Fit)",
                line=line_style,
                showlegend=False if is_comparison else True,
                hoverinfo='skip'
            ))

    # 레이아웃 설정 (Log Scale 고정)
    fig.update_layout(
        title="Dose-Response Comparison" if is_comparison else f"{datasets[0]['cell']} - {datasets[0]['drug']}",
        xaxis=dict(
            type="log",
            tickvals=x_ticks,
            ticktext=x_tick_labels,
            title=f"Concentration ({base_profile['unit']})",
            showgrid=True,
            gridcolor='rgba(255,255,255,0.1)'
        ),
        yaxis=dict(
            title="Viability (% of CON)",
            range=[0, 120],
            showgrid=True,
            gridcolor='rgba(255,255,255,0.1)'
        ),
        height=600,
        template="plotly_dark",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

# ============================================================================
# 5. 메인 앱 실행
# ============================================================================

def main():
    st.set_page_config(page_title="Drug Response Analysis", layout="wide")
    st.title("🧪 Cell Viability Dose-Response Analysis")
    
    # CSS 커스텀
    st.markdown("""
        <style>
        .stApp { background-color: #0E1117; color: white; }
        </style>
    """, unsafe_allow_html=True)

    # 사이드바
    with st.sidebar:
        st.header("Upload Files")
        files = st.file_uploader("Excel Files", accept_multiple_files=True, type=['xlsx', 'xls'])
        
        if files:
            data_store = []
            for f in files:
                data, err = process_file(f)
                if data:
                    data_store.append(data)
                    st.success(f"Loaded: {data['drug']} ({data['cell']})")
                else:
                    st.error(f"{f.name}: {err}")
            
            st.session_state['data'] = data_store

    # 메인 분석 탭
    if 'data' in st.session_state and st.session_state['data']:
        tab1, tab2 = st.tabs(["📊 Individual Analysis", "⚔️ Comparison"])
        
        with tab1:
            selected_idx = st.selectbox(
                "Select File", 
                range(len(st.session_state['data'])), 
                format_func=lambda i: st.session_state['data'][i]['file']
            )
            data = st.session_state['data'][selected_idx]
            
            col1, col2 = st.columns([1, 3])
            with col1:
                st.subheader("Summary")
                st.dataframe(data['summary'][['Label', 'Mean', 'SD']])
                
                # IC50 계산
                df = data['raw']
                p = fit_4pl(df['Conc'].values, df['Viability'].values)
                if p:
                    st.metric("IC50", f"{p['ic50']:.2f} {data['profile']['unit']}")
                    st.metric("R²", f"{p['r2']:.4f}")
                else:
                    st.warning("Fit failed (Check Data)")
                    
            with col2:
                fig = plot_dose_response([data], is_comparison=False)
                st.plotly_chart(fig, use_container_width=True)
                
        with tab2:
            st.subheader("Multi-Drug Comparison (Smoothed Curves)")
            indices = st.multiselect(
                "Select Datasets", 
                range(len(st.session_state['data'])), 
                default=range(len(st.session_state['data'])),
                format_func=lambda i: f"{st.session_state['data'][i]['cell']} - {st.session_state['data'][i]['drug']}"
            )
            
            if indices:
                datasets = [st.session_state['data'][i] for i in indices]
                # 단위 체크
                units = set(d['profile']['unit'] for d in datasets)
                if len(units) > 1:
                    st.warning("⚠️ Warning: Comparing drugs with different units (uM vs mg/mL). Axis set to first drug.")
                    
                fig_comp = plot_dose_response(datasets, is_comparison=True)
                st.plotly_chart(fig_comp, use_container_width=True)
                
    else:
        st.info("👈 Please upload Excel files to begin.")

if __name__ == "__main__":
    main()