# 安装指令（基于 uv）

在 Windows PowerShell 运行以下命令。

1) 安装 uv（如未安装）
```
pip install uv
```

2) 创建本地虚拟环境（存放在 .venv 目录）
```
uv venv --python 3.11
```

3) 激活虚拟环境
```
.venv\Scripts\activate
```

4) 安装项目依赖（使用已有的 pyproject.toml / uv.lock）
```
uv sync --frozen
```

5) （可选）在当前 shell 使用 uv 运行单条命令
```
uv run python main.py
```
