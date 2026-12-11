from typing import Optional
from config.loader import get_settings, Settings
from tools.registry import ToolRegistry, BaseTool
from tools.filesystem_tool import register_filesystem_tools
from tools.python_tool import register_python_tool
from tools.powershell_tool import register_powershell_tool
from tools.web_tool import register_web_tools
from tools.document_tool import register_utility_tools

def create_default_registry(settings: Optional[Settings] = None) -> ToolRegistry:
    """Builds and returns a registry populated with system tools, respecting offline mode."""
    cfg = settings or get_settings()
    registry = ToolRegistry()
    register_filesystem_tools(registry)
    register_python_tool(registry)
    register_powershell_tool(registry)
    register_utility_tools(registry)
    
    # Internet tools are optional and strictly excluded in offline mode
    if not cfg.offline_mode:
        register_web_tools(registry)
        
    return registry
