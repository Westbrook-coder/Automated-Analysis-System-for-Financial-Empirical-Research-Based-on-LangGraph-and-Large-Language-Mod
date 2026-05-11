"""
金融数据处理器 - 文件读取、结构侦测、语义映射
"""
import pandas as pd
import os
import json
from typing import Dict, List, Optional, Tuple
from langchain.tools import tool, ToolRuntime
from langchain_openai import ChatOpenAI
from coze_coding_utils.runtime_ctx.context import default_headers


@tool
def detect_data_structure(
    file_path: str,
    runtime: ToolRuntime
) -> str:
    """
    侦测数据文件结构（面板数据 vs 截面数据）
    
    Args:
        file_path: 文件路径（支持 csv, xlsx, xls）
        runtime: 工具运行时上下文
    
    Returns:
        JSON字符串，包含数据结构信息和列名
    """
    try:
        # 读取文件
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file_path)
        else:
            return json.dumps({
                "error": f"不支持的文件格式: {file_path}",
                "supported_formats": ["csv", "xlsx", "xls"]
            }, ensure_ascii=False)
        
        # 获取前5行和列名
        head_rows = df.head(5).to_dict(orient='records')
        columns = df.columns.tolist()
        shape = df.shape
        
        # 面板数据判定逻辑
        entity_keywords = ['stkcd', 'symbol', 'code', 'id', 'firm', 'company', 'ticker', '股票代码']
        time_keywords = ['year', 'date', 'time', 'quarter', '年份', '日期', '季度']
        
        entity_col = None
        time_col = None
        
        for col in columns:
            col_lower = col.lower()
            if any(kw in col_lower for kw in entity_keywords):
                entity_col = col
            if any(kw in col_lower for kw in time_keywords):
                time_col = col
        
        # 判定数据类型
        data_type = 'panel' if entity_col and time_col else 'cross_section'
        
        # 检测数据质量问题
        is_null_df = df.isnull()
        has_any_nan = is_null_df.any().any()  # type: ignore[return-value]
        data_quality = {
            "missing_values": is_null_df.sum().to_dict(),
            "has_nan": bool(has_any_nan),
            "row_count": shape[0],
            "col_count": shape[1]
        }
        
        result = {
            "success": True,
            "data_type": data_type,
            "columns": columns,
            "entity_col": entity_col,
            "time_col": time_col,
            "shape": shape,
            "sample_rows": head_rows,
            "data_quality": data_quality,
            "message": f"已检测到{'面板数据' if data_type == 'panel' else '截面数据'}，共 {shape[0]} 行、{shape[1]} 列"
        }
        
        if data_type == 'panel':
            result["message"] += f"。个体列为 {entity_col}，时间列为 {time_col}，是否正确？"
        
        return json.dumps(result, ensure_ascii=False, indent=2)
    
    except Exception as e:
        return json.dumps({
            "error": f"文件读取失败: {str(e)}",
            "success": False
        }, ensure_ascii=False)


@tool
def semantic_variable_mapping(
    user_intent: str,
    available_columns: List[str],
    runtime: ToolRuntime
) -> str:
    """
    使用LLM将用户自然语言描述映射到数据列名
    
    Args:
        user_intent: 用户的自然语言描述（如"分析创新对企业绩效的影响"）
        available_columns: 数据文件中的可用列名列表
        runtime: 工具运行时上下文
    
    Returns:
        JSON字符串，包含变量映射配置
    """
    ctx = runtime.context
    
    try:
        # 获取API配置
        api_key = os.getenv("COZE_WORKLOAD_IDENTITY_API_KEY")
        base_url = os.getenv("COZE_INTEGRATION_MODEL_BASE_URL")
        
        # 构建Prompt
        prompt = f"""你是一个金融计量经济学专家。请分析用户的自然语言需求，并将其映射到数据文件的列名。

用户需求：{user_intent}

数据文件中的可用列名：{available_columns}

请根据金融计量经济学的常见命名规范，识别以下内容：
1. Y（因变量/被解释变量）
2. X（核心自变量/解释变量）
3. Controls（控制变量）
4. Entity_Col（个体标识列，如果有）
5. Time_Col（时间标识列，如果有）

映射规则：
- "绩效"、"盈利"、"ROA"、"ROE" 等通常映射到财务绩效相关列
- "创新"、"研发"、"RD" 等通常映射到研发支出相关列
- "规模"、"size"、"资产" 等通常映射到公司规模相关列
- "杠杆"、"负债"、"lev" 等通常映射到资产负债率相关列
- 如果用户没有明确提及某类变量，但数据中有常见财务指标，可自动归类为控制变量

请以JSON格式返回，不要包含任何其他文字：
{{
  "Y": "列名或null",
  "X": "列名或null",
  "Controls": ["列名1", "列名2"],
  "Entity_Col": "列名或null",
  "Time_Col": "列名或null",
  "reasoning": "简短的映射理由说明"
}}
"""
        
        # 调用LLM
        llm = ChatOpenAI(
            model="doubao-seed-1-6-251015",
            api_key=api_key,
            base_url=base_url,
            temperature=0.3,
            default_headers=default_headers(ctx) if ctx else {}
        )
        
        response = llm.invoke(prompt)
        
        # 处理response.content，可能是str或list
        if isinstance(response.content, str):
            response_text = response.content.strip()
        elif isinstance(response.content, list):
            # 提取文本内容
            text_parts = [item.get("text", "") for item in response.content if isinstance(item, dict) and item.get("type") == "text"]
            response_text = " ".join(text_parts).strip()
        else:
            response_text = str(response.content).strip()
        
        # 清理可能的Markdown代码块标记
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        response_text = response_text.strip()
        
        # 解析JSON
        mapping = json.loads(response_text)
        
        return json.dumps({
            "success": True,
            "mapping": mapping,
            "message": f"变量映射完成：Y={mapping.get('Y')}, X={mapping.get('X')}, Controls={mapping.get('Controls')}"
        }, ensure_ascii=False, indent=2)
    
    except Exception as e:
        return json.dumps({
            "error": f"语义映射失败: {str(e)}",
            "success": False
        }, ensure_ascii=False)


@tool
def preprocess_data(
    file_path: str,
    config: str = "{}",
    runtime: ToolRuntime = None
) -> str:
    """
    数据预处理：缩尾处理、缺失值处理
    
    Args:
        file_path: 原始文件路径
        config: JSON格式的配置字符串，包含列名和处理参数（可选，默认为空对象）
        runtime: 工具运行时上下文（可选）
    
    Returns:
        JSON字符串，包含处理后的数据信息和统计
    
    Examples:
        - preprocess_data("assets/data.csv")  # 使用默认配置
        - preprocess_data("assets/data.csv", '{"winsorize_pct": 0.05}')  # 自定义缩尾比例
    """
    try:
        # 解析配置
        if not config or config.strip() == "{}":
            cfg = {}
        else:
            cfg = json.loads(config)
        
        # 读取文件
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        
        original_rows = len(df)
        
        # 获取需要处理的数值列
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        
        # 缩尾处理（默认上下1%）
        winsorize_cols = cfg.get('winsorize_cols', numeric_cols)
        winsorize_pct = cfg.get('winsorize_pct', 0.01)
        
        winsorized_info = []
        for col in winsorize_cols:
            if col in df.columns and df[col].dtype in ['int64', 'float64']:
                lower = df[col].quantile(winsorize_pct)
                upper = df[col].quantile(1 - winsorize_pct)
                df[col] = df[col].clip(lower, upper)
                winsorized_info.append(col)
        
        # 缺失值处理
        df_clean = df.dropna()
        removed_rows = original_rows - len(df_clean)
        
        result = {
            "success": True,
            "original_rows": original_rows,
            "cleaned_rows": len(df_clean),
            "removed_rows": removed_rows,
            "winsorized_columns": winsorized_info,
            "message": f"数据预处理完成：共剔除 {removed_rows} 行缺失数据；对 {len(winsorized_info)} 个数值列进行了 {winsorize_pct*100}% 缩尾处理",
            "columns": df_clean.columns.tolist(),
            "shape": df_clean.shape
        }
        
        return json.dumps(result, ensure_ascii=False, indent=2)
    
    except Exception as e:
        return json.dumps({
            "error": f"数据预处理失败: {str(e)}",
            "success": False
        }, ensure_ascii=False)
