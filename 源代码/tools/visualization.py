"""
结果可视化工具 - 散点拟合图、系数森林图、描述性统计表
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
import json
import base64
from io import BytesIO
from typing import Dict, List
from langchain.tools import tool, ToolRuntime
import warnings
warnings.filterwarnings('ignore')


@tool
def generate_scatter_plot(
    file_path: str,
    config: str = "{}",
    runtime: ToolRuntime = None
) -> str:
    """
    生成散点拟合图（X vs Y）
    
    Args:
        file_path: 数据文件路径
        config: JSON配置，包含X和Y列名。示例：'{"X":"RD_Spend","Y":"ROA"}'
        runtime: 工具运行时上下文（可选）
    
    Returns:
        JSON字符串，包含图片base64编码和说明
    """
    try:
        # 解析配置
        if not config or config.strip() == "{}":
            return json.dumps({
                "error": "缺少必需的配置。请提供JSON格式的配置，包含：X（X轴变量）、Y（Y轴变量）",
                "success": False,
                "example": '{"X":"RD_Spend","Y":"ROA"}'
            }, ensure_ascii=False)
        
        cfg = json.loads(config)
        
        # 读取数据
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        
        X = cfg.get('X')
        Y = cfg.get('Y')
        
        if not all([X, Y]):
            return json.dumps({
                "error": "缺少必需的列：X, Y",
                "success": False
            }, ensure_ascii=False)
        
        # 删除缺失值
        df_clean = df[[X, Y]].dropna()
        
        # 创建图表
        plt.figure(figsize=(10, 6))
        
        # 绘制散点图
        sns.scatterplot(x=X, y=Y, data=df_clean, alpha=0.6, s=50)
        
        # 绘制拟合线
        sns.regplot(x=X, y=Y, data=df_clean, scatter=False, color='red', line_kws={'linewidth': 2})
        
        # 设置中文字体和样式
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
        plt.xlabel(X, fontsize=12)
        plt.ylabel(Y, fontsize=12)
        plt.title(f'Scatter Plot with Regression Line: {Y} vs {X}', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 保存为base64
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close()
        
        # 计算相关系数
        selected_df = df_clean[[X, Y]]
        corr_matrix = selected_df.corr()  # type: ignore[return-value]
        correlation = float(corr_matrix.iloc[0, 1])
        
        result = {
            "success": True,
            "image_base64": img_base64,
            "correlation": float(correlation),
            "message": f"散点拟合图已生成，{X}与{Y}的相关系数为 {correlation:.4f}"
        }
        
        return json.dumps(result, ensure_ascii=False, indent=2)
    
    except Exception as e:
        return json.dumps({
            "error": f"散点图生成失败: {str(e)}",
            "success": False
        }, ensure_ascii=False)


@tool
def generate_forest_plot(
    regression_result: str,
    runtime: ToolRuntime
) -> str:
    """
    生成系数显著性森林图
    
    Args:
        regression_result: 回归结果的JSON字符串
        runtime: 工具运行时上下文
    
    Returns:
        JSON字符串，包含图片base64编码
    """
    try:
        # 解析回归结果
        reg_data = json.loads(regression_result)
        coefficients = reg_data.get('coefficients', [])
        
        if not coefficients:
            return json.dumps({
                "error": "回归结果中没有系数数据",
                "success": False
            }, ensure_ascii=False)
        
        # 过滤掉截距项（通常是Intercept或const）
        plot_data = [c for c in coefficients if c.get('variable', '').lower() not in ['intercept', 'const']]
        
        if not plot_data:
            return json.dumps({
                "error": "没有可绘制的系数（已过滤截距项）",
                "success": False
            }, ensure_ascii=False)
        
        # 准备数据
        variables = [c['variable'] for c in plot_data]
        coeffs = [c['coefficient'] for c in plot_data]
        lower_ci = [c['coefficient'] - 1.96 * c['std_error'] for c in plot_data]
        upper_ci = [c['coefficient'] + 1.96 * c['std_error'] for c in plot_data]
        significance = [c['significance'] for c in plot_data]
        
        # 创建图表
        plt.figure(figsize=(10, max(6, len(variables) * 0.8)))
        
        colors = ['red' if sig else 'blue' for sig in significance]
        
        # 绘制森林图
        for i, (var, coef, lower, upper, sig, color) in enumerate(zip(variables, coeffs, lower_ci, upper_ci, significance, colors)):
            # 横线表示置信区间
            plt.hlines(i, lower, upper, colors='gray', linewidth=2)
            # 点表示系数估计值
            plt.plot(coef, i, 'o', color=color, markersize=10, markeredgewidth=2)
            # 添加显著性标记
            if sig:
                plt.text(coef, i + 0.15, sig, ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # 绘制零线
        plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
        
        plt.yticks(range(len(variables)), variables)
        plt.xlabel('Coefficient Value with 95% Confidence Interval', fontsize=12)
        plt.title('Coefficient Forest Plot (with Significance)', fontsize=14, fontweight='bold')
        plt.grid(True, axis='x', alpha=0.3)
        plt.tight_layout()
        
        # 保存为base64
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close()
        
        result = {
            "success": True,
            "image_base64": img_base64,
            "coefficients_plotted": len(plot_data),
            "message": f"森林图已生成，包含 {len(plot_data)} 个系数"
        }
        
        return json.dumps(result, ensure_ascii=False, indent=2)
    
    except Exception as e:
        return json.dumps({
            "error": f"森林图生成失败: {str(e)}",
            "success": False
        }, ensure_ascii=False)


@tool
def generate_descriptive_stats(
    file_path: str,
    config: str = "{}",
    runtime: ToolRuntime = None
) -> str:
    """
    生成描述性统计表（Markdown/LaTeX格式）
    
    Args:
        file_path: 数据文件路径
        config: JSON配置，包含需要统计的列名。示例：'{"columns":["ROA","RD_Spend","Size","Lev"]}'
        runtime: 工具运行时上下文（可选）
    
    Returns:
        JSON字符串，包含Markdown和LaTeX格式的统计表
    """
    try:
        # 解析配置
        if not config or config.strip() == "{}":
            cfg = {}
        else:
            cfg = json.loads(config)
        
        # 读取数据
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        
        # 获取需要统计的列
        columns = cfg.get('columns', [])
        if not columns:
            # 如果没有指定列，自动选择数值列
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # 选择数值列
        df_numeric = df[columns].select_dtypes(include=[np.number])
        
        if df_numeric.empty:
            return json.dumps({
                "error": "没有找到可分析的数值列",
                "success": False
            }, ensure_ascii=False)
        
        # 计算描述性统计
        stats_df = pd.DataFrame({
            'Obs': df_numeric.count(),
            'Mean': df_numeric.mean(),
            'Std': df_numeric.std(),
            'Min': df_numeric.min(),
            '25%': df_numeric.quantile(0.25),
            '50%': df_numeric.median(),
            '75%': df_numeric.quantile(0.75),
            'Max': df_numeric.max()
        })
        
        # 格式化为4位小数
        stats_df = stats_df.round(4)
        
        # 生成Markdown表格
        markdown_table = stats_df.to_markdown()
        
        # 生成LaTeX表格
        latex_table = stats_df.to_latex(
            index=True,
            escape=False,
            column_format='lcccccccc',
            position='htbp'
        )
        
        # 转换为字典
        stats_dict = {}
        for col in stats_df.index:
            stats_dict[col] = {
                'Obs': int(stats_df.loc[col, 'Obs']),
                'Mean': float(stats_df.loc[col, 'Mean']),
                'Std': float(stats_df.loc[col, 'Std']),
                'Min': float(stats_df.loc[col, 'Min']),
                '25%': float(stats_df.loc[col, '25%']),
                '50%': float(stats_df.loc[col, '50%']),
                '75%': float(stats_df.loc[col, '75%']),
                'Max': float(stats_df.loc[col, 'Max'])
            }
        
        result = {
            "success": True,
            "markdown_table": markdown_table,
            "latex_table": latex_table,
            "statistics": stats_dict,
            "variables_analyzed": len(stats_df),
            "message": f"描述性统计表已生成，共分析 {len(stats_df)} 个变量"
        }
        
        return json.dumps(result, ensure_ascii=False, indent=2)
    
    except Exception as e:
        return json.dumps({
            "error": f"描述性统计生成失败: {str(e)}",
            "success": False
        }, ensure_ascii=False)
