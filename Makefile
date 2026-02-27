.PHONY: all info


# Configurations
VERSION=$(shell grep "^VERSION" app/core/version.py | sed 's/.*\"\(.*\)\"$$/\1/')
PYTHON_REQUIRED="Python 3.12"
RED=\033[0;31m
NC=\033[0m # No Color
GREEN=\033[0;32m

OSNAME=$(shell uname -o)
OSARCH=$(shell uname -m)
OSNAME_NORMAL=$(shell if [ "`uname -s`" = "Darwin" ]; then echo "MacOSX"; else echo `uname -s`; fi)

all: help

info:
	@echo OS = $(OSNAME) $(OSARCH)
	@echo $(PYTHON_REQUIRED)
	@echo current version = $(VERSION)

# 显示帮助信息
help: ## 显示帮助信息
	@echo '----'
	@grep -hE '^\S+:.*##' $(MAKEFILE_LIST) | \
	awk -F ':.*##' '{printf "\033[36mmake %s\033[0m: %s\n", $$1, $$2}' | \
	column -c2 -t -s :
	@echo '----'

# 如：make alembic-revision message="添加xxx表"
alembic-revision: ## 升级数据库迁移版本
	@echo 'Generating a new Alembic revision'
	alembic revision --autogenerate -m "$(message)" ; \

build-docker: ## 构建Docker镜像
	snz1dpctl make docker
