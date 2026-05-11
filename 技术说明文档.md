# 金融回归管理智能体 - 技术文档

## 目录

- [技术架构](#技术架构)
- [计量方法原理](#计量方法原理)
- [依赖环境](#依赖环境)
- [部署步骤](#部署步骤)
- [API接口说明](#api接口说明)
- [配置说明](#配置说明)
- [常见问题](#常见问题)

---

## 技术架构

### 系统架构图

```
┌─────────────────────────────────────────────────────────────┐
│                        用户界面层                              │
│                   (Web / CLI / API)                           │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                     Agent 核心层                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  FinancialRegressionAgent                           │   │
│  │  - 状态管理 (AgentState)                             │   │
│  │  - 消息处理 (MessagesState)                          │   │
│  │  - 记忆管理 (MemorySaver)                            │   │
│  └─────────────────────────────────────────────────────┘   │
└────────────────────┬────────────────────────────────────────┘
                     │
        ┌────────────┼────────────┬────────────┐
        ▼            ▼            ▼            ▼
┌──────────────┐ ┌───────────┐ ┌───────────┐ ┌──────────┐
│ 数据处理层   │ │ 回归分析层│ │ 可视化层  │ │ LLM层    │
├──────────────┤ ├───────────┤ ├───────────┤ ├──────────┤
│ 结构侦测     │ │ 面板回归  │ │ 散点图    │ │ 变量映射 │
│ 语义映射     │ │ DID       │ │ 森林图    │ │ 决策路由 │
│ 数据预处理   │ │ OLS       │ │ 统计表    │ │ 结果解读 │
│ 缺失值处理   │ │ VIF检验   │ │ 报告生成  │ │          │
└──────────────┘ └───────────┘ └───────────┘ └──────────┘
        │            │            │            │
        └────────────┼────────────┴────────────┘
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                      数据存储层                               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │ CSV/Excel    │  │ PostgreSQL   │  │ Memory       │     │
│  │ (原始数据)   │  │ (持久化存储) │  │ (短期记忆)   │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

### 核心组件说明

#### 1. Agent 核心层 (`src/agents/agent.py`)

**职责**：
- Agent实例的构建和初始化
- 工具注册和管理
- 状态管理（滑动窗口记忆）
- 消息路由和处理

**核心类**：
```python
class AgentState(MessagesState):
    """Agent状态管理，支持滑动窗口记忆"""
    messages: Annotated[list[AnyMessage], _windowed_messages]

def build_agent(ctx=None):
    """构建Agent实例"""
    return create_agent(
        model=llm,
        system_prompt=cfg.get("sp"),
        tools=[...],
        checkpointer=get_memory_saver(),
        state_schema=AgentState,
    )
```

#### 2. 数据处理层 (`src/tools/data_processor.py`)

**工具列表**：

| 工具名称 | 功能 | 输入 | 输出 |
|---------|------|------|------|
| `detect_data_structure` | 侦测数据结构 | 文件路径 | JSON（数据类型、列名、样本量） |
| `semantic_variable_mapping` | 语义变量映射 | 用户意图、可用列名 | JSON（变量映射配置） |
| `preprocess_data` | 数据预处理 | 文件路径、配置 | JSON（处理统计） |

**关键逻辑**：

```python
# 面板数据判定逻辑
entity_keywords = ['stkcd', 'symbol', 'code', 'id', 'firm', 'company']
time_keywords = ['year', 'date', 'time', 'quarter']

# 同时包含个体标识和时间标识 → 面板数据
data_type = 'panel' if entity_col and time_col else 'cross_section'
```

#### 3. 回归分析层 (`src/tools/regression_analysis.py`)

**工具列表**：

| 工具名称 | 功能 | 适用场景 |
|---------|------|---------|
| `run_panel_regression` | 双向固定效应回归 | 面板数据（最常用） |
| `run_did_regression` | 双重差分回归 | 政策评估、事件研究 |
| `run_ols_regression` | OLS回归 | 截面数据 |
| `calculate_vif` | VIF多重共线性检验 | 稳健性检验 |

**模型选择决策树**：

```
用户输入
    │
    ├─ 是否包含"政策"、"试点"、"实施前后"？
    │   ├─ 是 → DID回归
    │   └─ 否
    │
    ├─ 数据类型？
    │   ├─ 面板数据 → 双向固定效应（Two-way FE）
    │   └─ 截面数据 → OLS（异方差稳健标准误）
    │
    └─ 执行回归 + VIF检验
```

#### 4. 可视化层 (`src/tools/visualization.py`)

**工具列表**：

| 工具名称 | 功能 | 输出格式 |
|---------|------|---------|
| `generate_scatter_plot` | 散点拟合图 | Base64编码的PNG |
| `generate_forest_plot` | 系数森林图 | Base64编码的PNG |
| `generate_descriptive_stats` | 描述性统计表 | Markdown/LaTeX |

---

## 计量方法原理

### 1. 双向固定效应模型 (Two-way Fixed Effects)

#### 原理

面板数据的双向固定效应模型同时控制**个体异质性**和**时间异质性**：

```
Y_it = β0 + β1 * X_it + β2 * Controls_it + α_i + γ_t + ε_it
```

其中：
- `α_i`：个体固定效应（公司特质）
- `γ_t`：时间固定效应（宏观经济冲击）
- `ε_it`：随机误差项

#### 优势

1. **解决遗漏变量偏误**：控制不可观测的个体和时间固定因素
2. **提高估计效率**：利用面板数据的变异信息
3. **符合学术规范**：金融实证研究的标准模型

#### 实现代码

```python
from linearmodels.panel import PanelOLS

# 设置个体和时间索引
df = df.set_index(['stkcd', 'year'])

# 构建回归公式
formula = 'ROA ~ RD_Spend + Size + Lev + EntityEffects + TimeEffects'

# 运行回归（聚类稳健标准误）
model = PanelOLS.from_formula(formula, data=df)
results = model.fit(cov_type='clustered', cluster_entity=True)
```

#### 输出解读

```
                          PanelOLS Regression Results                         
================================================================================
Dep. Variable:                    ROA   R-squared:                        0.235
Estimator:                   PanelOLS   R-squared (Between):              0.187
No. Observations:                 100   R-squared (Within):               0.235
Date:                Mon Jan 01 2025   R-squared (Overall):              0.189
Time:                        12:00:00   Log-likelihood                    254.32
Cov. Estimator:                Clustered                                           
                                        F-statistic:                      12.456
Entities:                          10   P-value                           0.0001
Avg Obs:                       10.000   Distribution:                    F(3,87)
Min Obs:                       10.000                                           
Max Obs:                       10.000                                           
--------------------------------------------------------------------------------
                  Parameter  Std. Err.    T-stat    P-value    Lower CI    Upper CI
--------------------------------------------------------------------------------
RD_Spend           0.0542      0.0180      3.010      0.0034      0.0185      0.0899 ***
Size               0.1234      0.0450      2.742      0.0072      0.0341      0.2127 **
Lev               -0.0231      0.0152     -1.519      0.1322     -0.0533      0.0071
--------------------------------------------------------------------------------
F-test for Poolability: 45.234                          P-value: 0.0000
Hausman Test:        23.456                          P-value: 0.0000
```

**显著性标记**：
- `***` p < 0.01（非常显著）
- `**` p < 0.05（显著）
- `*` p < 0.10（边际显著）

### 2. 双重差分 (Difference-in-Differences)

#### 原理

用于评估政策或干预效果，通过比较处理组和对照组在政策前后的变化：

```
Y_it = β0 + β1 * Treat_i + β2 * Post_t + β3 * (Treat_i * Post_t) + ε_it
```

其中：
- `Treat_i`：处理组标识（1=处理组，0=对照组）
- `Post_t`：时间标识（1=政策后，0=政策前）
- `β3`：DID交互项系数，代表政策净效应

#### 前提假设

1. **平行趋势假设**：政策前，处理组和对照组的趋势一致
2. **共同冲击**：处理组和对照组受到相同的宏观冲击影响
3. **政策外生性**：政策实施时间不与个体特征相关

#### 实现代码

```python
# 生成交互项
df['DID'] = df['Treat'] * df['Post']

# 构建公式
formula = 'Y ~ Treat + Post + DID + Controls'

# 运行OLS回归
results = ols(formula, data=df).fit()
```

### 3. OLS回归（截面数据）

#### 原理

普通最小二乘法，适用于截面数据：

```
Y_i = β0 + β1 * X_i + β2 * Controls_i + ε_i
```

#### 稳健性处理

使用HC3（异方差稳健标准误）解决异方差问题：

```python
model = ols(formula, data=df)
results = model.fit(cov_type='HC3')
```

### 4. VIF多重共线性检验

#### 原理

方差膨胀因子衡量自变量之间的相关性：

```
VIF_j = 1 / (1 - R_j²)
```

其中 `R_j²` 是将变量j对其他自变量回归的R²。

#### 判定标准

- **VIF < 5**：无多重共线性问题
- **5 ≤ VIF < 10**：中度多重共线性，需关注
- **VIF ≥ 10**：严重多重共线性，建议移除变量

#### 实现代码

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor

for i, var in enumerate(explanatory_vars):
    vif_value = variance_inflation_factor(df_clean.values, i)
    print(f"{var}: VIF = {vif_value:.2f}")
```

---

## 依赖环境

### Python 版本

- **最低要求**：Python 3.9+
- **推荐版本**：Python 3.10+

### 核心依赖

#### 数据处理

```txt
pandas>=2.0.0
numpy>=1.24.0
openpyxl>=3.1.0  # Excel文件支持
```

#### 统计分析

```txt
linearmodels>=0.13.0   # 面板数据回归
statsmodels>=0.14.0    # OLS回归、VIF检验
scipy>=1.10.0          # 科学计算
```

#### 可视化

```txt
matplotlib>=3.7.0      # 基础绘图
seaborn>=0.12.0        # 统计绘图
```

#### LLM和Agent框架

```txt
langchain>=0.1.0
langgraph>=0.0.0
coze-coding-dev-sdk    # 内置SDK
langchain-openai>=0.1.0
```

#### 数据库（可选）

```txt
psycopg>=3.1.0         # PostgreSQL连接
psycopg-pool>=3.1.0    # 连接池管理
```

### 系统依赖

```txt
# Linux
build-essential
libpq-dev

# macOS
brew install postgresql

# Windows
无需额外依赖
```

### 完整依赖列表

查看 `requirements.txt`：

```txt
pandas==2.0.3
numpy==1.24.3
openpyxl==3.1.5
linearmodels==0.13.0
statsmodels==0.14.1
matplotlib==3.7.2
seaborn==0.12.2
langchain==0.1.0
langgraph==0.0.0
langchain-openai==0.1.0
psycopg==3.1.0
psycopg-pool==3.1.0
scipy==1.11.0
```

---

## 部署步骤

### 环境准备

#### 1. 创建虚拟环境（推荐）

```bash
# 使用venv
python -m venv venv
source venv/bin/activate  # Linux/macOS
# 或
venv\Scripts\activate  # Windows

# 使用conda
conda create -n financial-agent python=3.10
conda activate financial-agent
```

#### 2. 安装依赖

```bash
# 克隆项目
git clone <repository-url>
cd financial-regression-agent

# 安装依赖
pip install -r requirements.txt

# 验证安装
python -c "import linearmodels; print('linearmodels:', linearmodels.__version__)"
python -c "import statsmodels; print('statsmodels:', statsmodels.__version__)"
```

### 配置设置

#### 1. 环境变量配置

创建 `.env` 文件：

```bash
# API配置
COZE_WORKLOAD_IDENTITY_API_KEY=your_api_key_here
COZE_INTEGRATION_MODEL_BASE_URL=https://api.example.com/v1

# 工作目录
COZE_WORKSPACE_PATH=/workspace/projects

# 数据库配置（可选）
DB_URL=postgresql://user:password@localhost:5432/financial_db
```

#### 2. Agent配置

编辑 `config/agent_llm_config.json`：

```json
{
  "config": {
    "model": "doubao-seed-1-8-251228",
    "temperature": 0.7,
    "top_p": 0.9,
    "max_completion_tokens": 10000,
    "timeout": 600,
    "thinking": "disabled"
  },
  "sp": "# 角色定义\n你是金融计量经济学专家代理...",
  "tools": [
    "detect_data_structure",
    "semantic_variable_mapping",
    "preprocess_data",
    "run_panel_regression",
    "run_did_regression",
    "run_ols_regression",
    "calculate_vif",
    "generate_scatter_plot",
    "generate_forest_plot",
    "generate_descriptive_stats"
  ]
}
```

### 数据库初始化（可选）

如果使用PostgreSQL存储记忆：

```bash
# 创建数据库
createdb financial_db

# 初始化Schema
python -c "
from storage.memory.memory_saver import get_memory_saver
get_memory_saver()
print('Database initialized')
"
```

### 启动服务

#### 开发模式

```bash
# 直接运行测试
python -c "
from src.agents.agent import build_agent
agent = build_agent()
print('Agent initialized successfully')
"

# 运行主程序
python -m src.main
```

#### 生产模式

```bash
# 使用Gunicorn（推荐）
gunicorn -w 4 -k uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:8000 \
    --timeout 900 \
    src.main:app

# 或使用Uvicorn
uvicorn src.main:app --host 0.0.0.0 --port 8000 --workers 4
```

#### Docker部署（可选）

创建 `Dockerfile`：

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app/src:$PYTHONPATH
ENV COZE_WORKSPACE_PATH=/app

EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

构建和运行：

```bash
docker build -t financial-agent .
docker run -p 8000:8000 \
    -e COZE_WORKLOAD_IDENTITY_API_KEY=your_key \
    financial-agent
```

### 验证部署

```bash
# 健康检查
curl http://localhost:8000/health

# 测试数据结构侦测
curl -X POST http://localhost:8000/api/detect-structure \
    -H "Content-Type: application/json" \
    -d '{"file_path": "assets/test_panel_data.csv"}'

# 测试完整分析流程
curl -X POST http://localhost:8000/api/analyze \
    -H "Content-Type: application/json" \
    -d '{
        "file_path": "assets/test_panel_data.csv",
        "user_intent": "分析研发投入对企业绩效的影响"
    }'
```

---

## API接口说明

### 基础信息

- **Base URL**：`http://localhost:8000`
- **Content-Type**：`application/json`
- **认证**：Bearer Token（可选）

### 接口列表

#### 1. 健康检查

**端点**：`GET /health`

**描述**：检查服务状态

**响应**：

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "timestamp": "2025-01-01T12:00:00Z"
}
```

---

#### 2. 数据结构侦测

**端点**：`POST /api/detect-structure`

**描述**：侦测数据文件结构（面板/截面）

**请求参数**：

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| file_path | string | 是 | 数据文件路径 |
| sheet_name | string | 否 | Excel工作表名（可选） |

**请求示例**：

```bash
curl -X POST http://localhost:8000/api/detect-structure \
    -H "Content-Type: application/json" \
    -d '{
        "file_path": "assets/test_panel_data.csv"
    }'
```

**响应示例**：

```json
{
  "success": true,
  "data_type": "panel",
  "columns": ["stkcd", "year", "ROA", "RD_Spend", "Size", "Lev", "SOE"],
  "entity_col": "stkcd",
  "time_col": "year",
  "shape": [100, 7],
  "data_quality": {
    "missing_values": {"stkcd": 0, "year": 0, "ROA": 0, ...},
    "has_nan": false,
    "row_count": 100,
    "col_count": 7
  },
  "message": "已检测到面板数据，共 100 行、7 列"
}
```

---

#### 3. 语义变量映射

**端点**：`POST /api/map-variables`

**描述**：将自然语言映射到数据列名

**请求参数**：

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| user_intent | string | 是 | 用户自然语言描述 |
| available_columns | array | 是 | 可用列名列表 |

**请求示例**：

```bash
curl -X POST http://localhost:8000/api/map-variables \
    -H "Content-Type: application/json" \
    -d '{
        "user_intent": "分析创新对企业绩效的影响",
        "available_columns": ["stkcd", "year", "ROA", "RD_Spend", "Size", "Lev"]
    }'
```

**响应示例**：

```json
{
  "success": true,
  "mapping": {
    "Y": "ROA",
    "X": "RD_Spend",
    "Controls": ["Size", "Lev"],
    "Entity_Col": "stkcd",
    "Time_Col": "year",
    "reasoning": "根据金融计量经济学命名规范，'创新'映射到RD_Spend，'绩效'映射到ROA"
  },
  "message": "变量映射完成：Y=ROA, X=RD_Spend, Controls=['Size', 'Lev']"
}
```

---

#### 4. 运行回归分析

**端点**：`POST /api/run-regression`

**描述**：执行回归分析（面板/DID/OLS）

**请求参数**：

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| file_path | string | 是 | 数据文件路径 |
| model_type | string | 是 | 模型类型：panel / did / ols |
| config | object | 是 | 回归配置 |
| config.Y | string | 是 | 因变量 |
| config.X | string | 是 | 自变量 |
| config.Controls | array | 否 | 控制变量 |
| config.Entity_Col | string | 否 | 个体列（面板数据必需） |
| config.Time_Col | string | 否 | 时间列（面板数据必需） |
| config.Treat_Col | string | 否 | 处理组列（DID必需） |
| config.Post_Col | string | 否 | 时间列（DID必需） |

**请求示例（面板回归）**：

```bash
curl -X POST http://localhost:8000/api/run-regression \
    -H "Content-Type: application/json" \
    -d '{
        "file_path": "assets/test_panel_data.csv",
        "model_type": "panel",
        "config": {
            "Y": "ROA",
            "X": "RD_Spend",
            "Controls": ["Size", "Lev"],
            "Entity_Col": "stkcd",
            "Time_Col": "year"
        }
    }'
```

**响应示例**：

```json
{
  "success": true,
  "model_type": "Two-way Fixed Effects (PanelOLS)",
  "formula": "ROA ~ RD_Spend + Size + Lev + EntityEffects + TimeEffects",
  "observations": 100,
  "entities": 10,
  "r_squared_within": 0.235,
  "r_squared_between": 0.187,
  "r_squared_overall": 0.189,
  "coefficients": [
    {
      "variable": "RD_Spend",
      "coefficient": 0.0542,
      "std_error": 0.0180,
      "t_stat": 3.010,
      "p_value": 0.0034,
      "significance": "***"
    },
    {
      "variable": "Size",
      "coefficient": 0.1234,
      "std_error": 0.0450,
      "t_stat": 2.742,
      "p_value": 0.0072,
      "significance": "**"
    },
    {
      "variable": "Lev",
      "coefficient": -0.0231,
      "std_error": 0.0152,
      "t_stat": -1.519,
      "p_value": 0.1322,
      "significance": ""
    }
  ],
  "summary": "PanelOLS Regression Results...",
  "message": "面板回归完成：共 100 个观测值，10 个个体。模型R²（组内）为 0.235"
}
```

---

#### 5. VIF检验

**端点**：`POST /api/calculate-vif`

**描述**：计算方差膨胀因子检验多重共线性

**请求参数**：

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| file_path | string | 是 | 数据文件路径 |
| config.X | string | 是 | 自变量 |
| config.Controls | array | 否 | 控制变量 |

**请求示例**：

```bash
curl -X POST http://localhost:8000/api/calculate-vif \
    -H "Content-Type: application/json" \
    -d '{
        "file_path": "assets/test_panel_data.csv",
        "config": {
            "X": "RD_Spend",
            "Controls": ["Size", "Lev"]
        }
    }'
```

**响应示例**：

```json
{
  "success": true,
  "max_vif": 5.32,
  "has_high_multicollinearity": false,
  "vif_results": [
    {
      "variable": "RD_Spend",
      "vif": 4.12,
      "has_multicollinearity": false
    },
    {
      "variable": "Size",
      "vif": 5.32,
      "has_multicollinearity": false
    },
    {
      "variable": "Lev",
      "vif": 3.78,
      "has_multicollinearity": false
    }
  ],
  "message": "VIF检验完成，最大VIF值为 5.32。不存在严重的多重共线性问题。"
}
```

---

#### 6. 生成散点图

**端点**：`POST /api/generate-scatter-plot`

**描述**：生成散点拟合图

**请求参数**：

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| file_path | string | 是 | 数据文件路径 |
| config.X | string | 是 | X轴变量 |
| config.Y | string | 是 | Y轴变量 |

**响应示例**：

```json
{
  "success": true,
  "image_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
  "correlation": 0.9263,
  "message": "散点拟合图已生成，RD_Spend与ROA的相关系数为 0.9263"
}
```

**使用Base64解码查看图片**：

```python
import base64
from PIL import Image
from io import BytesIO

image_data = base64.b64decode(response['image_base64'])
image = Image.open(BytesIO(image_data))
image.show()
```

---

#### 7. 生成描述性统计表

**端点**：`POST /api/generate-descriptive-stats`

**描述**：生成描述性统计表（Markdown/LaTeX格式）

**请求参数**：

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| file_path | string | 是 | 数据文件路径 |
| config.columns | array | 否 | 需要统计的列名（不指定则统计所有数值列） |

**请求示例**：

```bash
curl -X POST http://localhost:8000/api/generate-descriptive-stats \
    -H "Content-Type: application/json" \
    -d '{
        "file_path": "assets/test_panel_data.csv",
        "config": {
            "columns": ["ROA", "RD_Spend", "Size", "Lev"]
        }
    }'
```

**响应示例**：

```json
{
  "success": true,
  "markdown_table": "| 变量 | Obs | Mean | Std | Min | Max |\n|------|-----|------|-----|-----|-----|\n| ROA | 100 | 0.087 | 0.015 | 0.052 | 0.112 |",
  "latex_table": "\\begin{tabular}{lcccccc}\n\\hline\n变量 & Obs & Mean & Std & Min & Max \\\\\n\\hline\nROA & 100 & 0.087 & 0.015 & 0.052 & 0.112 \\\\\n\\hline\n\\end{tabular}",
  "statistics": {
    "ROA": {"Obs": 100, "Mean": 0.087, "Std": 0.015, "Min": 0.052, "Max": 0.112},
    "RD_Spend": {"Obs": 100, "Mean": 0.022, "Std": 0.008, "Min": 0.005, "Max": 0.041}
  },
  "variables_analyzed": 4,
  "message": "描述性统计表已生成，共分析 4 个变量"
}
```

---

#### 8. 完整分析流程

**端点**：`POST /api/analyze`

**描述**：执行完整的回归分析流程（一键分析）

**请求参数**：

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| file_path | string | 是 | 数据文件路径 |
| user_intent | string | 是 | 用户分析意图 |
| model_type | string | 否 | 模型类型（不指定则自动选择） |

**请求示例**：

```bash
curl -X POST http://localhost:8000/api/analyze \
    -H "Content-Type: application/json" \
    -d '{
        "file_path": "assets/test_panel_data.csv",
        "user_intent": "分析研发投入对企业绩效的影响，控制公司规模和资产负债率"
    }'
```

**响应示例**：

```json
{
  "success": true,
  "workflow": [
    {"step": 1, "name": "数据结构侦测", "status": "completed", "result": {...}},
    {"step": 2, "name": "语义变量映射", "status": "completed", "result": {...}},
    {"step": 3, "name": "数据预处理", "status": "completed", "result": {...}},
    {"step": 4, "name": "描述性统计", "status": "completed", "result": {...}},
    {"step": 5, "name": "VIF检验", "status": "completed", "result": {...}},
    {"step": 6, "name": "回归分析", "status": "completed", "result": {...}},
    {"step": 7, "name": "可视化", "status": "completed", "result": {...}}
  ],
  "final_report": {
    "model_type": "Two-way Fixed Effects",
    "key_findings": "研发投入对企业绩效有显著正向影响（β=0.054, p<0.01）",
    "tables": {...},
    "charts": {...}
  }
}
```

---

### 错误响应格式

所有API接口在失败时返回统一格式：

```json
{
  "success": false,
  "error": {
    "code": "ERROR_CODE",
    "message": "错误描述信息",
    "details": "详细错误信息（可选）"
  }
}
```

**常见错误码**：

| 错误码 | 说明 |
|--------|------|
| INVALID_FILE | 文件格式不支持或文件不存在 |
| MISSING_COLUMNS | 缺少必需的列 |
| INVALID_CONFIG | 配置参数错误 |
| INSUFFICIENT_DATA | 数据量不足 |
| MODEL_ERROR | 模型执行失败 |

---

## 配置说明

### Agent配置 (`config/agent_llm_config.json`)

#### 配置项说明

| 字段 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| config.model | string | 使用的模型ID | doubao-seed-1-8-251228 |
| config.temperature | float | 输出随机性（0-2） | 0.7 |
| config.top_p | float | 核采样概率（0-1） | 0.9 |
| config.max_completion_tokens | int | 最大输出token数 | 10000 |
| config.timeout | int | 超时时间（秒） | 600 |
| config.thinking | string | 思考模式 | disabled |
| sp | string | 系统提示词 | - |
| tools | array | 可用工具列表 | - |

#### 温度参数指南

```
0.0-0.3: 确定性输出（代码生成、数据分析）
0.4-0.6: 平衡模式（一般对话）
0.7-0.9: 创造性模式（文本生成）
1.0-2.0: 高创造性模式（创意写作）
```

### 环境变量

| 变量名 | 说明 | 必填 |
|--------|------|------|
| COZE_WORKLOAD_IDENTITY_API_KEY | API密钥 | 是 |
| COZE_INTEGRATION_MODEL_BASE_URL | 模型API地址 | 是 |
| COZE_WORKSPACE_PATH | 工作目录路径 | 否 |
| DB_URL | 数据库连接字符串 | 否 |

---

## 常见问题

### 1. 工具调用失败

**问题**：`缺少必需参数: preprocess_data() missing 1 required positional argument: 'config'`

**解决方案**：
- 确保所有工具的config参数有默认值`"{}"`
- 检查工具定义是否正确

```python
@tool
def preprocess_data(
    file_path: str,
    config: str = "{}",  # 必须有默认值
    runtime: ToolRuntime = None  # 必须有默认值
) -> str:
    # ...
```

### 2. 面板数据回归失败

**问题**：`ValueError: The multi-index contains duplicate entries`

**解决方案**：
- 检查个体标识和时间标识的组合是否唯一
- 使用 `df.drop_duplicates()` 去重

```python
df = df.drop_duplicates(subset=[entity_col, time_col])
```

### 3. VIF值过大

**问题**：`max_vif > 10`，存在严重多重共线性

**解决方案**：
- 移除相关性高的变量
- 使用主成分分析（PCA）
- 合并相关变量

### 4. 内存不足

**问题**：处理大数据集时内存溢出

**解决方案**：
- 分批次处理数据
- 使用Dask替代Pandas
- 增加系统内存

### 5. 图表显示乱码

**问题**：中文字符显示为方块

**解决方案**：

```python
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
```

### 6. 数据库连接失败

**问题**：`AsyncConnectionPool open with no running loop`

**解决方案**：
- 检查DB_URL配置是否正确
- 确保PostgreSQL服务正在运行
- 自动降级到MemorySaver（已实现）

---

## 性能优化

### 1. 数据预处理优化

```python
# 使用Categorical类型减少内存
df['stkcd'] = df['stkcd'].astype('category')
df['year'] = df['year'].astype('int16')
```

### 2. 并行计算

```python
from concurrent.futures import ThreadPoolExecutor

def process_file(file_path):
    # 处理单个文件
    pass

with ThreadPoolExecutor(max_workers=4) as executor:
    executor.map(process_file, file_list)
```

### 3. 缓存机制

```python
from functools import lru_cache

@lru_cache(maxsize=128)
def detect_data_structure_cached(file_path: str):
    # 缓存结果
    return detect_data_structure(file_path)
```

---

## 安全建议

1. **API密钥保护**：不要将API密钥提交到版本控制系统
2. **输入验证**：验证用户上传的文件路径，防止路径遍历攻击
3. **资源限制**：限制文件大小和处理时间
4. **数据脱敏**：处理敏感数据时进行脱敏

---

## 许可证

MIT License

---

## 联系方式

- 项目地址：[GitHub Repository]
- 文档地址：[Documentation]
- 问题反馈：[Issues]
