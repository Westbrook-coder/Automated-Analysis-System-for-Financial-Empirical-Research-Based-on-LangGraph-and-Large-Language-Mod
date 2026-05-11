"""
金融回归管理智能体
提供自动化的金融回归分析能力，包括：
1. 智能感知与结构识别
2. 语义-变量映射
3. 回归策略自动路由
4. 全自动化执行工作流
"""
import os
import json
from typing import Annotated
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage
from coze_coding_utils.runtime_ctx.context import default_headers
from storage.memory.memory_saver import get_memory_saver

# 导入工具
from tools.data_processor import detect_data_structure, semantic_variable_mapping, preprocess_data
from tools.regression_analysis import run_panel_regression, run_did_regression, run_ols_regression, calculate_vif
from tools.visualization import generate_scatter_plot, generate_forest_plot, generate_descriptive_stats

LLM_CONFIG = "config/agent_llm_config.json"

# 默认保留最近 20 轮对话 (40 条消息)
MAX_MESSAGES = 40

def _windowed_messages(old, new):
    """滑动窗口: 只保留最近 MAX_MESSAGES 条消息"""
    return add_messages(old, new)[-MAX_MESSAGES:] # type: ignore

class AgentState(MessagesState):
    messages: Annotated[list[AnyMessage], _windowed_messages]

def build_agent(ctx=None):
    workspace_path = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")
    config_path = os.path.join(workspace_path, LLM_CONFIG)
    
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    
    api_key = os.getenv("COZE_WORKLOAD_IDENTITY_API_KEY")
    base_url = os.getenv("COZE_INTEGRATION_MODEL_BASE_URL")
    
    llm = ChatOpenAI(
        model=cfg['config'].get("model"),
        api_key=api_key,
        base_url=base_url,
        temperature=cfg['config'].get('temperature', 0.7),
        streaming=True,
        timeout=cfg['config'].get('timeout', 600),
        extra_body={
            "thinking": {
                "type": cfg['config'].get('thinking', 'disabled')
            }
        },
        default_headers=default_headers(ctx) if ctx else {}
    )
    
    return create_agent(
        model=llm,
        system_prompt=cfg.get("sp"),
        tools=[
            detect_data_structure,
            semantic_variable_mapping,
            preprocess_data,
            run_panel_regression,
            run_did_regression,
            run_ols_regression,
            calculate_vif,
            generate_scatter_plot,
            generate_forest_plot,
            generate_descriptive_stats
        ],
        checkpointer=get_memory_saver(),
        state_schema=AgentState,
    )
