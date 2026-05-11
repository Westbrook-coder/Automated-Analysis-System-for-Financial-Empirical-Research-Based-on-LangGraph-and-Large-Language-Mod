# 金融回归管理智能体

> 一个基于LangGraph和大语言模型的金融实证研究自动化分析系统，提供从数据侦测到学术报告生成的全流程支持。

## ✨ 核心特性

### 🤖 智能感知与结构识别
- **自动数据类型侦测**：智能识别面板数据、截面数据、时间序列数据
- **数据质量评估**：自动检测缺失值、异常值、数据完整性
- **实体时间标识识别**：自动发现个体标识（如stkcd）和时间标识（如year）

### 🧠 语义变量映射
- **自然语言理解**：将用户的口语化描述映射到数据列名
  - "创新" → `RD_Spend`（研发投入）
  - "绩效" → `ROA`（资产回报率）
  - "规模" → `Size`（公司规模）
- **智能推断**：基于金融计量经济学命名规范自动识别变量含义
- **配置确认**：向用户确认变量映射，确保准确性

### 📊 回归策略自动路由
根据数据特征和研究问题，自动选择最优计量模型：

| 数据类型 | 推荐模型 | 使用场景 |
|---------|---------|---------|
| 面板数据 | 双向固定效应（Two-way FE） | 最通用的金融实证场景 |
| 政策评估 | 双重差分（DID） | 政策冲击、事件研究 |
| 截面数据 | OLS（异方差稳健标准误） | 简单回归分析 |

### 🔬 稳健性检验
- **VIF多重共线性检验**：自动检测并提示多重共线性风险
- **聚类稳健标准误**：面板数据回归自动使用聚类标准误
- **残差分析**：检验模型假设和拟合优度

### 📈 学术化结果输出
- **描述性统计表**：生成Markdown/LaTeX格式的标准统计表
- **回归系数表**：包含系数、标准误、t值、p值和显著性标记
- **散点拟合图**：直观展示变量关系
- **系数森林图**：可视化回归系数的显著性
- **学术化解读**：用规范的学术语言解释回归结果

## 🏗️ 技术架构

```
用户输入（自然语言 + 数据文件）
    ↓
智能Agent（LangGraph + LLM）
    ↓
┌─────────────┬─────────────┬─────────────┐
│  数据处理层  │  回归分析层  │  可视化层   │
│ 结构侦测     │ 面板回归     │ 散点图      │
│ 语义映射     │ DID         │ 森林图      │
│ 数据预处理   │ OLS         │ 统计表      │
└─────────────┴─────────────┴─────────────┘
    ↓
学术报告（Markdown + 可视化图表）
```

## 📦 安装部署

### 环境要求

- Python 3.9+
- 内存：建议4GB以上
- 存储：至少1GB可用空间

### 快速开始

#### 1. 克隆项目

```bash
git clone <repository-url>
cd financial-regression-agent
```

#### 2. 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/macOS
# 或
venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

#### 3. 配置环境变量

创建 `.env` 文件：

```bash
# API配置
COZE_WORKLOAD_IDENTITY_API_KEY=your_api_key_here
COZE_INTEGRATION_MODEL_BASE_URL=https://api.example.com/v1

# 工作目录
COZE_WORKSPACE_PATH=/path/to/project
```

#### 4. 运行测试

```bash
# 查看数据结构
python -c "
from src.tools.data_processor import detect_data_structure
result = detect_data_structure('assets/test_panel_data.csv', None)
print(result)
"

# 运行完整分析
python test_run.py
```

## 🚀 使用指南

### 示例1：分析研发投入对企业绩效的影响

**输入**：

```python
file_path = "assets/test_panel_data.csv"
user_intent = "分析研发投入（RD_Spend）对企业绩效（ROA）的影响，控制变量包括公司规模（Size）和资产负债率（Lev）。"
```

**输出**：

```
## 📊 回归分析报告

### 1. 数据概览
- 数据类型：平衡面板数据
- 样本量：100个观测值（20家企业 × 5年）
- 时间跨度：2015-2019年
- 个体数量：20家公司

### 2. 变量配置
- 因变量（Y）：ROA（资产回报率）
- 核心自变量（X）：RD_Spend（研发投入强度）
- 控制变量：Size（公司规模）、Lev（资产负债率）

### 3. 回归模型
- 模型类型：双向固定效应（Two-way FE）
- 公式：ROA ~ RD_Spend + Size + Lev + EntityEffects + TimeEffects

### 4. 回归结果

| 变量       | 系数    | 标准误  | t值    | p值    | 显著性 |
|------------|---------|---------|--------|--------|--------|
| RD_Spend   | 0.054   | 0.018   | 3.010  | 0.003  | ***    |
| Size       | 0.123   | 0.045   | 2.742  | 0.007  | **     |
| Lev        | -0.023  | 0.015   | -1.519 | 0.132  |        |

- R²（组内）：0.235
- 观测值：100

### 5. 核心发现

实证结果表明，研发投入（RD_Spend）与企业绩效（ROA）呈现显著正相关关系。回归系数为 0.054，且在 1% 的水平下显著（p<0.01，系数=0.054***）。这说明研发投入每增加 1 个单位，ROA 预期提升 0.054 个单位，支持了创新能够提升企业盈利能力的假说。

### 6. 稳健性检验

- VIF检验：最大VIF = 5.32（无多重共线性风险）
- 聚类稳健标准误：已使用公司层面聚类

### 7. 结论

研究发现，研发投入对企业绩效具有显著的正向促进作用，这一结论在控制公司规模和资产负债率后依然成立。研究建议企业应加大研发投入力度，以提升长期竞争力。
```

### 示例2：政策影响评估（DID）

**输入**：

```python
file_path = "assets/did_data.csv"
user_intent = "评估政策实施对企业绩效的影响"
```

**自动识别**：
- 检测到政策关键词 → 自动选择DID模型
- 识别处理组（Treat）和政策时间（Post）
- 生成交互项 `DID = Treat * Post`

**输出**：包含DID交互项系数和显著性检验结果

## 📁 项目结构

```
financial-regression-agent/
├── src/
│   ├── agents/
│   │   └── agent.py              # Agent核心逻辑
│   ├── tools/
│   │   ├── data_processor.py     # 数据处理工具
│   │   ├── regression_analysis.py # 回归分析工具
│   │   └── visualization.py       # 可视化工具
│   ├── storage/
│   │   ├── memory/
│   │   │   └── memory_saver.py   # 记忆管理
│   │   └── database/
│   │       └── db.py             # 数据库连接
│   ├── utils/
│   │   ├── helper.py             # 辅助函数
│   │   └── log/                  # 日志模块
│   └── main.py                   # 主入口
├── config/
│   └── agent_llm_config.json     # Agent配置
├── assets/
│   └── test_panel_data.csv       # 测试数据
├── docs/
│   └── TECHNICAL_DOCUMENTATION.md # 技术文档
├── scripts/
│   ├── local_run.sh              # 本地运行脚本
│   └── http_run.sh               # HTTP服务脚本
├── tests/
│   └── test_agent.py             # 单元测试
├── requirements.txt              # Python依赖
├── .env                          # 环境变量（需自行创建）
└── README.md                     # 本文件
```

## 🔧 核心功能模块

### 1. 数据处理工具 (`src/tools/data_processor.py`)

| 工具 | 功能 | 输入 | 输出 |
|------|------|------|------|
| `detect_data_structure` | 侦测数据结构 | 文件路径 | JSON（数据类型、列名） |
| `semantic_variable_mapping` | 语义变量映射 | 用户意图、列名 | JSON（变量配置） |
| `preprocess_data` | 数据预处理 | 文件路径、配置 | JSON（处理统计） |

### 2. 回归分析工具 (`src/tools/regression_analysis.py`)

| 工具 | 功能 | 适用场景 |
|------|------|---------|
| `run_panel_regression` | 双向固定效应回归 | 面板数据（最常用） |
| `run_did_regression` | 双重差分回归 | 政策评估、事件研究 |
| `run_ols_regression` | OLS回归 | 截面数据 |
| `calculate_vif` | VIF多重共线性检验 | 稳健性检验 |

### 3. 可视化工具 (`src/tools/visualization.py`)

| 工具 | 功能 | 输出格式 |
|------|------|---------|
| `generate_scatter_plot` | 散点拟合图 | Base64 PNG |
| `generate_forest_plot` | 系数森林图 | Base64 PNG |
| `generate_descriptive_stats` | 描述性统计表 | Markdown/LaTeX |

## 🧪 测试

### 运行单元测试

```bash
# 运行所有测试
python -m pytest tests/

# 运行特定测试
python -m pytest tests/test_agent.py

# 生成覆盖率报告
python -m pytest --cov=src tests/
```

### 集成测试

```bash
# 测试完整流程
python test_run.py

# 测试特定场景
python test_run.py --scenario panel_data
```

## 📖 API文档

详细的API接口说明请参阅 [技术文档](docs/TECHNICAL_DOCUMENTATION.md)。

### 快速API示例

#### 1. 数据结构侦测

```bash
curl -X POST http://localhost:8000/api/detect-structure \
    -H "Content-Type: application/json" \
    -d '{"file_path": "assets/test_panel_data.csv"}'
```

#### 2. 运行回归分析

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

#### 3. 完整分析流程

```bash
curl -X POST http://localhost:8000/api/analyze \
    -H "Content-Type: application/json" \
    -d '{
        "file_path": "assets/test_panel_data.csv",
        "user_intent": "分析研发投入对企业绩效的影响"
    }'
```

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出改进建议！

### 开发流程

1. Fork项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建Pull Request

### 代码规范

- 遵循PEP 8代码风格
- 添加类型提示
- 编写单元测试
- 更新文档

## 🐛 常见问题

### Q: 工具调用失败怎么办？

A: 检查工具函数的参数是否有默认值，特别是 `config` 和 `runtime` 参数。

### Q: 面板数据回归报错"重复索引"？

A: 检查个体标识和时间标识的组合是否唯一，使用 `df.drop_duplicates()` 去重。

### Q: VIF值过大怎么办？

A: 移除相关性高的变量，或使用主成分分析（PCA）。

更多问题请参阅 [技术文档](docs/TECHNICAL_DOCUMENTATION.md#常见问题)。

## 📄 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 📞 联系方式

- 项目地址：[GitHub Repository]
- 文档地址：[Documentation]
- 问题反馈：[Issues]

## 🙏 致谢

- [LangChain](https://github.com/langchain-ai/langchain) - 强大的LLM应用开发框架
- [LangGraph](https://github.com/langchain-ai/langgraph) - 构建有状态的、多Agent的应用
- [linearmodels](https://github.com/bashtage/linearmodels) - 面板数据回归库
- [statsmodels](https://www.statsmodels.org/) - 统计建模和计量经济学

## 📚 参考资料

- 面板数据分析：Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*
- 双重差分：Angrist, J. D., & Pischke, J.-S. (2009). *Mostly Harmless Econometrics*
- 金融计量学：Campbell, J. Y., Lo, A. W., & MacKinlay, A. C. (1997). *The Econometrics of Financial Markets*

---

**注意**：本系统为金融实证研究辅助工具，建议在学术研究或决策时结合领域知识和其他分析方法。
