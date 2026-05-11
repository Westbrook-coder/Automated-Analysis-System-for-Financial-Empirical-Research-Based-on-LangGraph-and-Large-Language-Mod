"""
回归分析工具 - 面板回归、DID、OLS及稳健性检验
"""
import pandas as pd
import numpy as np
import json
from typing import Dict, List, Optional
from langchain.tools import tool, ToolRuntime
import warnings
warnings.filterwarnings('ignore')


@tool
def run_panel_regression(
    file_path: str,
    config: str = "{}",
    runtime: ToolRuntime = None
) -> str:
    """
    运行面板数据回归（双向固定效应）
    
    Args:
        file_path: 数据文件路径
        config: JSON配置，包含Y, X, Controls, Entity_Col, Time_Col。示例：'{"Y":"ROA","X":"RD_Spend","Controls":["Size","Lev"],"Entity_Col":"stkcd","Time_Col":"year"}'
        runtime: 工具运行时上下文（可选）
    
    Returns:
        JSON字符串，包含回归结果、系数表、统计量
    
    Examples:
        - run_panel_regression("assets/data.csv", '{"Y":"ROA","X":"RD_Spend","Controls":["Size"],"Entity_Col":"stkcd","Time_Col":"year"}')
    """
    try:
        # 解析配置
        if not config or config.strip() == "{}":
            return json.dumps({
                "error": "缺少必需的回归配置。请提供JSON格式的配置，包含：Y（因变量）、X（自变量）、Controls（控制变量）、Entity_Col（个体列）、Time_Col（时间列）",
                "success": False,
                "example": '{"Y":"ROA","X":"RD_Spend","Controls":["Size","Lev"],"Entity_Col":"stkcd","Time_Col":"year"}'
            }, ensure_ascii=False)
        
        cfg = json.loads(config)
        
        # 读取数据
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        
        # 获取列名
        Y = cfg.get('Y')
        X = cfg.get('X')
        Controls = cfg.get('Controls', [])
        Entity_Col = cfg.get('Entity_Col')
        Time_Col = cfg.get('Time_Col')
        
        # 检查必需列
        if not all([Y, X, Entity_Col, Time_Col]):
            return json.dumps({
                "error": "缺少必需的列配置：Y, X, Entity_Col, Time_Col",
                "success": False
            }, ensure_ascii=False)
        
        # 设置实体和时间索引
        df = df.set_index([Entity_Col, Time_Col])
        
        # 构建回归公式
        formula = f"{Y} ~ {X}"
        if Controls:
            formula += " + " + " + ".join(Controls)
        formula += " + EntityEffects + TimeEffects"
        
        # 尝试使用linearmodels
        try:
            from linearmodels.panel import PanelOLS
            
            # 运行面板回归
            model = PanelOLS.from_formula(formula, data=df)
            results = model.fit(cov_type='clustered', cluster_entity=True)
            
            # 提取结果
            summary_text = str(results.summary)
            
            # 解析系数
            coef_data = []
            for var_name in results.params.index:
                p_value = results.pvalues[var_name]
                t_stat = results.tstats[var_name]
                std_err = results.std_errors[var_name]
                
                # 判断显著性
                significance = ""
                if p_value < 0.01:
                    significance = "***"
                elif p_value < 0.05:
                    significance = "**"
                elif p_value < 0.1:
                    significance = "*"
                
                coef_data.append({
                    "variable": var_name,
                    "coefficient": float(results.params[var_name]),
                    "std_error": float(std_err),
                    "t_stat": float(t_stat),
                    "p_value": float(p_value),
                    "significance": significance
                })
            
            # R²和统计量
            r_squared = float(results.rsquared_within)
            r_squared_between = float(results.rsquared_between)
            r_squared_overall = float(results.rsquared_overall)
            
            n_obs = int(results.nobs)
            n_entities = len(df.index.get_level_values(0).unique())
            
            result = {
                "success": True,
                "model_type": "Two-way Fixed Effects (PanelOLS)",
                "formula": formula,
                "observations": n_obs,
                "entities": n_entities,
                "r_squared_within": r_squared,
                "r_squared_between": r_squared_between,
                "r_squared_overall": r_squared_overall,
                "coefficients": coef_data,
                "summary": summary_text,
                "message": f"面板回归完成：共 {n_obs} 个观测值，{n_entities} 个个体。模型R²（组内）为 {r_squared:.4f}"
            }
            
        except ImportError:
            # 如果没有linearmodels，使用简单的OLS作为备选
            from statsmodels.formula.api import ols
            
            formula_simple = f"{Y} ~ {X}"
            if Controls:
                formula_simple += " + " + " + ".join(Controls)
            
            model = ols(formula_simple, data=df.reset_index())
            results = model.fit(cov_type='cluster', cov_kwds={'groups': df.reset_index()[Entity_Col]})
            
            # 解析结果
            coef_data = []
            for var_name in results.params.index:
                p_value = results.pvalues[var_name]
                t_stat = results.tvalues[var_name]
                std_err = results.bse[var_name]
                
                significance = ""
                if p_value < 0.01:
                    significance = "***"
                elif p_value < 0.05:
                    significance = "**"
                elif p_value < 0.1:
                    significance = "*"
                
                coef_data.append({
                    "variable": var_name,
                    "coefficient": float(results.params[var_name]),
                    "std_error": float(std_err),
                    "t_stat": float(t_stat),
                    "p_value": float(p_value),
                    "significance": significance
                })
            
            result = {
                "success": True,
                "model_type": "OLS with Clustered Standard Errors (linearmodels未安装)",
                "formula": formula_simple,
                "observations": int(results.nobs),
                "r_squared": float(results.rsquared),
                "r_squared_adj": float(results.rsquared_adj),
                "coefficients": coef_data,
                "summary": str(results.summary()),
                "message": f"OLS回归完成：共 {results.nobs} 个观测值，R²为 {results.rsquared:.4f}"
            }
        
        return json.dumps(result, ensure_ascii=False, indent=2)
    
    except Exception as e:
        return json.dumps({
            "error": f"面板回归失败: {str(e)}",
            "success": False,
            "details": str(e)
        }, ensure_ascii=False)


@tool
def run_did_regression(
    file_path: str,
    config: str = "{}",
    runtime: ToolRuntime = None
) -> str:
    """
    运行双重差分（DID）回归
    
    Args:
        file_path: 数据文件路径
        config: JSON配置，包含Y, Treat_Col, Post_Col, Controls。示例：'{"Y":"ROA","Treat_Col":"Treat","Post_Col":"Post","Controls":["Size"]}'
        runtime: 工具运行时上下文（可选）
    
    Returns:
        JSON字符串，包含DID回归结果
    """
    try:
        # 解析配置
        if not config or config.strip() == "{}":
            return json.dumps({
                "error": "缺少必需的回归配置。请提供JSON格式的配置，包含：Y（因变量）、Treat_Col（处理组列）、Post_Col（时间列）、Controls（控制变量）",
                "success": False,
                "example": '{"Y":"ROA","Treat_Col":"Treat","Post_Col":"Post","Controls":["Size"]}'
            }, ensure_ascii=False)
        
        cfg = json.loads(config)
        
        # 读取数据
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        
        Y = cfg.get('Y')
        Treat_Col = cfg.get('Treat_Col')
        Post_Col = cfg.get('Post_Col')
        Controls = cfg.get('Controls', [])
        
        if not all([Y, Treat_Col, Post_Col]):
            return json.dumps({
                "error": "缺少必需的列：Y, Treat_Col, Post_Col",
                "success": False
            }, ensure_ascii=False)
        
        # 生成交互项
        df['DID'] = df[Treat_Col] * df[Post_Col]
        
        # 构建公式
        formula = f"{Y} ~ {Treat_Col} + {Post_Col} + DID"
        if Controls:
            formula += " + " + " + ".join(Controls)
        
        # 运行OLS
        from statsmodels.formula.api import ols
        model = ols(formula, data=df)
        results = model.fit()
        
        # 提取DID系数
        did_coef = None
        did_pvalue = None
        did_significance = ""
        
        if 'DID' in results.params.index:
            did_coef = float(results.params['DID'])
            did_pvalue = float(results.pvalues['DID'])
            
            if did_pvalue < 0.01:
                did_significance = "***"
            elif did_pvalue < 0.05:
                did_significance = "**"
            elif did_pvalue < 0.1:
                did_significance = "*"
        
        # 解析所有系数
        coef_data = []
        for var_name in results.params.index:
            p_value = results.pvalues[var_name]
            t_stat = results.tvalues[var_name]
            
            significance = ""
            if p_value < 0.01:
                significance = "***"
            elif p_value < 0.05:
                significance = "**"
            elif p_value < 0.1:
                significance = "*"
            
            coef_data.append({
                "variable": var_name,
                "coefficient": float(results.params[var_name]),
                "std_error": float(results.bse[var_name]),
                "t_stat": float(t_stat),
                "p_value": float(p_value),
                "significance": significance
            })
        
        result = {
            "success": True,
            "model_type": "Difference-in-Differences (DID)",
            "formula": formula,
            "observations": int(results.nobs),
            "r_squared": float(results.rsquared),
            "did_coefficient": did_coef,
            "did_p_value": did_pvalue,
            "did_significance": did_significance,
            "coefficients": coef_data,
            "summary": str(results.summary()),
            "message": f"DID回归完成：DID交互项系数为 {did_coef:.4f}，{did_significance if did_significance else '不显著'}"
        }
        
        return json.dumps(result, ensure_ascii=False, indent=2)
    
    except Exception as e:
        return json.dumps({
            "error": f"DID回归失败: {str(e)}",
            "success": False
        }, ensure_ascii=False)


@tool
def run_ols_regression(
    file_path: str,
    config: str = "{}",
    runtime: ToolRuntime = None
) -> str:
    """
    运行普通OLS回归（截面数据）
    
    Args:
        file_path: 数据文件路径
        config: JSON配置，包含Y, X, Controls。示例：'{"Y":"ROA","X":"RD_Spend","Controls":["Size"]}'
        runtime: 工具运行时上下文（可选）
    
    Returns:
        JSON字符串，包含OLS回归结果
    """
    try:
        # 解析配置
        if not config or config.strip() == "{}":
            return json.dumps({
                "error": "缺少必需的回归配置。请提供JSON格式的配置，包含：Y（因变量）、X（自变量）、Controls（控制变量）",
                "success": False,
                "example": '{"Y":"ROA","X":"RD_Spend","Controls":["Size"]}'
            }, ensure_ascii=False)
        
        cfg = json.loads(config)
        
        # 读取数据
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        
        Y = cfg.get('Y')
        X = cfg.get('X')
        Controls = cfg.get('Controls', [])
        
        if not all([Y, X]):
            return json.dumps({
                "error": "缺少必需的列：Y, X",
                "success": False
            }, ensure_ascii=False)
        
        # 构建公式
        formula = f"{Y} ~ {X}"
        if Controls:
            formula += " + " + " + ".join(Controls)
        
        # 运行OLS
        from statsmodels.formula.api import ols
        model = ols(formula, data=df)
        results = model.fit(cov_type='HC3')  # 异方差稳健标准误
        
        # 解析系数
        coef_data = []
        for var_name in results.params.index:
            p_value = results.pvalues[var_name]
            t_stat = results.tvalues[var_name]
            
            significance = ""
            if p_value < 0.01:
                significance = "***"
            elif p_value < 0.05:
                significance = "**"
            elif p_value < 0.1:
                significance = "*"
            
            coef_data.append({
                "variable": var_name,
                "coefficient": float(results.params[var_name]),
                "std_error": float(results.bse[var_name]),
                "t_stat": float(t_stat),
                "p_value": float(p_value),
                "significance": significance
            })
        
        result = {
            "success": True,
            "model_type": "OLS with Robust Standard Errors (HC3)",
            "formula": formula,
            "observations": int(results.nobs),
            "r_squared": float(results.rsquared),
            "r_squared_adj": float(results.rsquared_adj),
            "coefficients": coef_data,
            "summary": str(results.summary()),
            "message": f"OLS回归完成：共 {results.nobs} 个观测值，R²为 {results.rsquared:.4f}"
        }
        
        return json.dumps(result, ensure_ascii=False, indent=2)
    
    except Exception as e:
        return json.dumps({
            "error": f"OLS回归失败: {str(e)}",
            "success": False
        }, ensure_ascii=False)


@tool
def calculate_vif(
    file_path: str,
    config: str = "{}",
    runtime: ToolRuntime = None
) -> str:
    """
    计算方差膨胀因子（VIF）检验多重共线性
    
    Args:
        file_path: 数据文件路径
        config: JSON配置，包含X和Controls。示例：'{"X":"RD_Spend","Controls":["Size","Lev"]}'
        runtime: 工具运行时上下文（可选）
    
    Returns:
        JSON字符串，包含各变量的VIF值
    """
    try:
        # 解析配置
        if not config or config.strip() == "{}":
            return json.dumps({
                "error": "缺少必需的VIF配置。请提供JSON格式的配置，包含：X（自变量）、Controls（控制变量）",
                "success": False,
                "example": '{"X":"RD_Spend","Controls":["Size","Lev"]}'
            }, ensure_ascii=False)
        
        cfg = json.loads(config)
        
        # 读取数据
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        
        X = cfg.get('X')
        Controls = cfg.get('Controls', [])
        
        # 准备自变量
        explanatory_vars = [X] + Controls if X else Controls
        
        # 检查是否有足够的变量
        if len(explanatory_vars) < 2:
            return json.dumps({
                "error": "至少需要2个自变量才能计算VIF",
                "success": False
            }, ensure_ascii=False)
        
        # 删除缺失值
        df_clean = df[explanatory_vars].dropna()
        
        # 计算VIF
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        
        vif_data = []
        max_vif = 0
        
        for i, var in enumerate(explanatory_vars):
            vif_value = variance_inflation_factor(df_clean.values, i)
            vif_data.append({
                "variable": var,
                "vif": float(vif_value),
                "has_multicollinearity": vif_value > 10
            })
            max_vif = max(max_vif, vif_value)
        
        result = {
            "success": True,
            "max_vif": float(max_vif),
            "has_high_multicollinearity": max_vif > 10,
            "vif_results": vif_data,
            "message": f"VIF检验完成，最大VIF值为 {max_vif:.2f}" + 
                     ("。存在多重共线性风险（VIF > 10），建议移除高VIF变量。" if max_vif > 10 else "。不存在严重的多重共线性问题。")
        }
        
        return json.dumps(result, ensure_ascii=False, indent=2)
    
    except Exception as e:
        return json.dumps({
            "error": f"VIF计算失败: {str(e)}",
            "success": False
        }, ensure_ascii=False)
