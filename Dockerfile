# 第一阶段：构建Python依赖
ARG CUDA_VERSION=13.0.2
FROM docker.m.daocloud.io/nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04 AS builder

# 安装系统依赖，包括编译工具
RUN apt-get update && apt-get install -y \
    tzdata python3.12 python3.12-venv gcc g++ make \
    && ln -sf /usr/share/zoneinfo/Asia/Shanghai /etc/localtime \
    && echo "Asia/Shanghai" > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 创建Python虚拟环境
RUN python3.12 -m venv /app/.venv

# 复制依赖文件
COPY requirements.txt .

ENV PATH="$PATH:/app/.venv/bin"

# 安装Python依赖
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    && pip install --no-cache-dir -r requirements.txt

# 第二阶段：运行阶段
ARG CUDA_VERSION
FROM docker.m.daocloud.io/nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04

RUN apt-get update && apt-get install -y \
    tzdata python3.12 python3.12-venv curl \
    && ln -sf /usr/share/zoneinfo/Asia/Shanghai /etc/localtime \
    && echo "Asia/Shanghai" > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ=Asia/Shanghai

# 设置工作目录
WORKDIR /app

# 从构建阶段复制Python依赖
COPY --from=builder /app/.venv /app/.venv

ENV PATH="$PATH:/app/.venv/bin"

# 创建必要的目录
RUN mkdir -p tmp data

# 复制应用代码
COPY . .

# 启动命令
CMD ["python", "start_server.py"]
